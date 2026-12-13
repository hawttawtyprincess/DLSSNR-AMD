// The per-item body of fswin_t.comp, moved here unchanged so that the
// persistent kernels can instantiate it once per live-tile mask (NR_EDGE_BODIES).
// Everything it declares is local to one instantiation. NR_LIVE (set by the
// includer) is the compile-time mask of the window's in-image tiles; NR_MG,
// NR_MGA and NR_MGK read it.
    const uint wbase = nr_wx * uint(NR_WIN * NR_C);
#if NR_HWAVES
    const uint tok0  = 0u;              // the wave owns every token
    const int  nrhw_h = int(wave);      // ... and exactly one head
    // **An opaque zero, to keep NIR from CSE'ing the LDS operand loads.**
    // `nr_graph` dispatches every fused Swin kernel with gridZ = 1
    // (nr_graph.cpp: `d.gz = 1`), so this is always zero - and nothing in the
    // shader lets the compiler prove it. Two loads of the same fragment whose
    // offsets differ by a distinct multiple of it cannot be merged, so a
    // fragment is re-read where it is used instead of being held live across a
    // whole stage: sixty-four CSE'd fragments were 128 VGPRs. Loads inside one
    // expand pair or one QKV pass share a constant and still merge, which is
    // the reuse those shapes exist for.
    const uint nr_opaque = gl_WorkGroupID.z;
    // 16 elements keeps the offset's alignment provable - a byte-aligned
    // dynamic term would cost the ds_load_b64 lowering.
#define NR_OPQ(kk) (nr_opaque * ((kk) * 16u))
#else
    const uint tok0  = wave * uint(NR_MTOK);
#endif
#if NR_HWAVES
#define NR_SCR_ARR lds_y
#define NR_SCR_OFF (NR_LXB_ uint(nrhw_h) * 256u)
#else
#define NR_SCR_ARR wave_lds[wave]
#define NR_SCR_OFF 0u
#endif
#if NR_ACTIVATION_LUT
    for(uint i=tid*16u;i<NR_ACTIVATION_LUT_SIZE;i+=uint(NR_THREADS)*16u) {
        fe4m3vec4 v[4];
        for(int j=0;j<4;++j) v[j]=act_lut4[(pc.rsd_off+i)/4u+uint(j)];
        for(int j=0;j<16;++j) nr_act_lds[i+uint(j)]=v[j/4][j%4];
    }
    barrier();
#endif

#ifdef NR_FUSED_UPS_PROJECT
    // One 4x4 half-resolution patch feeds this complete 8x8 output window.
    // Gather once via wave_lds, perform all 64 input-channel products, then replicate locally.
    NR_FRAG_B upsrc[4];
    for(int k=0;k<4;++k) {
        for(uint nr_i=lane;nr_i<256u;nr_i+=32u) {
            const uint ups_slot=nr_i>>4u, c_in=nr_i&15u;
            const uint ups_px=uint(clamp(4*int(nr_wx)+2*pc.shift+int(ups_slot%4u),0,int(pc.blend_itiles_x*4u)-1));
            const uint ups_py=uint(clamp(4*int(nr_wy)+2*pc.shift_y+int(ups_slot/4u),0,int(pc.blend_itiles_y*4u)-1));
            const uint ups_tile=(ups_py/4u)*pc.blend_itiles_x+ups_px/4u;
            const uint ups_in_slot=(ups_py%4u)*4u+ups_px%4u;
            wave_lds[wave][nr_i]=NR_ACT_B8(pc.blend_p_off+(ups_tile*4u+uint(k))*256u+ups_in_slot*16u, c_in);
        }
        subgroupBarrier();
        NR_LOAD_B(upsrc[k],wave_lds[wave],0u,16u);
        subgroupBarrier();
    }
    for(int n=0;n<2;++n) {
        NR_FRAG_ACC acc=NR_ACC_ZERO;
        for(int k=0;k<4;++k) {
            NR_FRAG_A w;
            NR_LOAD_A(w,wgt_e4m3,pc.ups_weight_off+uint(n*4+k)*256u,16u);
            NR_MMA(acc,w,upsrc[k]);
        }
        NR_FRAG_ACC16 half_result;
        for(int j=0;j<8;++j)half_result[j]=NR_F16(acc[j]);
        NR_UPS_STORE(half_result,uint(n)*256u);
    }
    barrier();
#endif

#ifdef NR_WIDE_UPS_PROJECT
#if NR_PERSIST_UPS
    [[dont_flatten]] if (nr_ups_layer) {
#endif
    NR_FRAG_B upsrc[2*NR_CF];
    // Stage 0 gathers into wave-owned lds_x slots (dead until Stage 1a after barrier() below,
    // and never overlapping NrUpsProj which aliases lds_y at offset 0).
    const uint ups_scr=NR_LXB_ uint(nrhw_h)*256u;
    for(int k=0;k<2*NR_CF;++k) {
        for(uint nr_i=lane;nr_i<256u;nr_i+=32u) {
            const uint ups_slot=nr_i>>4u, c_in=nr_i&15u;
            const uint ups_px=uint(clamp(4*int(nr_wx)+2*pc.shift+int(ups_slot%4u),0,int(pc.blend_itiles_x*4u)-1));
            const uint ups_py=uint(clamp(4*int(nr_wy)+2*pc.shift_y+int(ups_slot/4u),0,int(pc.blend_itiles_y*4u)-1));
            const uint ups_tile=(ups_py/4u)*pc.blend_itiles_x+ups_px/4u;
            const uint ups_in_slot=(ups_py%4u)*4u+ups_px%4u;
#ifdef NR_WIDE_UPS_VIEW
            const uint token=ups_tile*16u+ups_in_slot;
            const uint ch=uint(k)*16u+c_in;
            if(pc.blend_o_off==0u) {
                lds_x[ups_scr+nr_i]=NR_ACT_B8(pc.blend_p_off+(ups_tile*uint(2*NR_CF)+uint(k))*256u+ups_in_slot*16u, c_in);
            } else {
                const uint W=pc.blend_o_off,H=pc.blend_mode;
                const uint rw=(W+3u)/4u*4u,rh=(H+3u)/4u*4u;
                const uint x=(token/16u%(rw/4u))*4u+token%4u;
                const uint y=(token/16u/(rw/4u))*4u+token%16u/4u;
                const uint p=(ch/16u)*rw*rh+y*rw+x;
                const uint sc=p/(W*H)*16u+ch%16u,pixel=p%(W*H);
                const uint sx=pixel%W,sy=pixel/W;
                const uint st=(sy/4u*(W/4u)+sx/4u)*16u+sy%4u*4u+sx%4u;
                NR_E4M3 v=NR_E4M3(0.0);
                if(y<rh && sc<uint(2*NR_C) && sx<(W/4u)*4u)
                    v=act_e4m3[pc.blend_p_off+(st/16u*uint(2*NR_CF)+sc/16u)*256u+st%16u*16u+sc%16u];
                lds_x[ups_scr+nr_i]=v;
            }
#else
            lds_x[ups_scr+nr_i]=NR_ACT_B8(pc.blend_p_off+(ups_tile*uint(2*NR_CF)+uint(k))*256u+ups_in_slot*16u, c_in);
#endif
        }
        subgroupBarrier();
        NR_LOAD_B(upsrc[k],lds_x,ups_scr,16u);
        subgroupBarrier();
    }
    for(int n=0;n<NR_DF;++n) {
        const uint nf=uint(nrhw_h*NR_DF+n);
        NR_FRAG_ACC acc=NR_ACC_ZERO;
        for(int k=0;k<2*NR_CF;++k) {
            NR_FRAG_A w;
            NR_LOAD_A(w,wgt_e4m3,pc.ups_weight_off+(nf*uint(2*NR_CF)+uint(k))*256u,16u);
            NR_MMA(acc,w,upsrc[k]);
        }
        NR_FRAG_ACC16 half_result;
        for(int j=0;j<8;++j)half_result[j]=NR_F16(acc[j]);
        NR_UPS_STORE(half_result,nf*256u);
    }
    barrier();
#if NR_PERSIST_UPS
    }
#endif
#endif

    // ---- stage 1: e = act(E . x) -----------------------------------------
    NR_PROF_STAGE(1)
    // x is the B operand and never leaves registers; the MLP residual reads the
    // same fragments later.
    // The tile each token fragment lives in. In window-major mode this is the
    // same arithmetic NR_TILE was doing; in image mode it is the only place the
    // window's position enters, and the output epilogue reuses it unchanged.
    uint tbase[NR_MF];
    for (int m = 0; m < NR_MF; ++m)
#if NR_IMAGE
        tbase[m] = pc.x_off + nr_tile_base((tok0 + uint(m) * 16u) / 16u);
#else
        tbase[m] = NR_TILE(pc.x_off + wbase, tok0 + uint(m) * 16u, 0u, uint(NR_C));
#endif
#if !NR_HWAVES
    NR_FRAG_B xb[NR_MF][NR_CF];
    NR_FRAG_ACC16 x_acc[NR_MF][NR_CF];
#endif
#if NR_HWAVES
#define NR_XB(m, k) xbk[m]
#else
#define NR_XB(m, k) xb[m][k]
#endif
#ifdef NR_FUSED_IMAGE_INPUT
    NR_FRAG_B16 image_features[NR_MF];
    for(int m=0;m<NR_MF;++m)
        NR_LOAD_B(image_features[m],input_features,(tok0+uint(m)*16u)*16u,16u);
#endif
#if NR_HWAVES
    // Write this wave's [slot][c_in] tiles directly into lds_x (same RowMajor tile layout
    // NR_LOAD_B reads back ColumnMajor and NR_LOAD_ACC_COL reads for Stage 2 residual).
#if NR_PERSIST_UPS
    [[dont_flatten]] if (!nr_ups_layer) {
        for (int m = 0; m < NR_MF; ++m)
            for (int d = 0; d < NR_DF; ++d) {
                const uint k = uint(nrhw_h * NR_DF + d);
                const uint dst = NR_LXB_ (uint(m) * uint(NR_CF) + k) * 256u;
                const bool oob = nr_tile_oob(uint(m));
                for (uint nr_i = lane; nr_i < 256u; nr_i += 32u)
                    lds_x[dst + nr_i] = oob ? NR_E4M3(0.0) : act_e4m3[tbase[m] + k * 256u + nr_i];
            }
    } else
#endif
    for (int m = 0; m < NR_MF; ++m)
        for (int d = 0; d < NR_DF; ++d) {
            const uint k = uint(nrhw_h * NR_DF + d);
            const uint dst = NR_LXB_ (uint(m) * uint(NR_CF) + k) * 256u;
#ifdef NR_FUSED_UPS_BLEND
            const uint q=uint(m);
            const uint tx=uint(clamp(2*int(nr_wx)+pc.shift+int(q&1u),0,int(pc.tiles_x)-1));
            const uint ty=uint(clamp(2*int(nr_wy)+pc.shift_y+int(q>>1u),0,int(pc.tiles_y)-1));
            const uint stw=pc.blend_stiles_x!=0u?pc.blend_stiles_x:pc.blend_tiles_x;
            const uint stile=ty*stw+tx;
            const bool oob=nr_tile_oob(uint(m));
            for (uint nr_i=lane;nr_i<256u;nr_i+=32u) {
                const uint slot=nr_i>>4u, c_in=nr_i&15u;
                const uint dx=slot%4u, dy=slot/4u;
                const uint ipx=min((4u*tx+dx)/2u,pc.blend_itiles_x*4u-1u);
                const uint ipy=min((4u*ty+dy)/2u,pc.blend_itiles_y*4u-1u);
                const uint itile=(ipy/4u)*pc.blend_itiles_x+ipx/4u;
                const uint islot=(ipy%4u)*4u+ipx%4u;
                const uint ch=k*16u+c_in;
#ifdef NR_WIDE_UPS_PROJECT
                const uint local_slot=((q>>1u)*2u+dy/2u)*4u+(q&1u)*2u+dx/2u;
                NR_F16 pv=NR_UPS_ONE(k*256u+local_slot*16u+c_in);
#else
                NR_F16 pv=act_f16[pc.blend_p_off+(itile*uint(NR_CF)+k)*256u+islot*16u+c_in];
#endif
                NR_F16 sv=NR_F16(act_e4m3[pc.blend_s_off+(stile*uint(NR_CF)+k)*256u+slot*16u+c_in]);
                NR_F16 sp=NR_F16(sv*wgt_f16[pc.blend_g_off+ch]);
                lds_x[dst+nr_i]=oob ? NR_E4M3(0.0) : nr_quant_e4m3(NR_F16(pv+sp));
            }
#else
#if NR_IMAGE
            const bool oob = nr_tile_oob(uint(m));
#else
            const bool oob = false;
#endif
            for (uint nr_i = lane; nr_i < 256u; nr_i += 32u)
                lds_x[dst + nr_i] = oob ? NR_E4M3(0.0) : act_e4m3[tbase[m] + k * 256u + nr_i];
#endif
        }
    barrier();
#else
    for (int m = 0; m < NR_MF; ++m)
        for (int k = 0; k < NR_CF; ++k) {
#ifdef NR_INPUT_F16
#ifdef NR_FUSED_IMAGE_INPUT
            NR_FRAG_A16 lift;
            NR_LOAD_A(lift,wgt_f16,pc.image_lift_off+uint(k)*256u,16u);
            NR_FRAG_ACC lifted=NR_ACC_ZERO;NR_MMA(lifted,lift,image_features[m]);
            x_acc[m][k]=NR_NARROW_ACC(lifted);
#elif defined(NR_FUSED_UPS_BLEND)
            const uint q=(tok0+uint(m)*16u)/16u;
            const uint tx=uint(clamp(2*int(nr_wx)+pc.shift+int(q&1u),0,int(pc.tiles_x)-1));
            const uint ty=uint(clamp(2*int(nr_wy)+pc.shift_y+int(q>>1u),0,int(pc.tiles_y)-1));
            const uint stw=pc.blend_stiles_x!=0u?pc.blend_stiles_x:pc.blend_tiles_x;
            const uint stile=ty*stw+tx;
            for(uint nr_i=lane;nr_i<256u;nr_i+=32u) {
                const uint slot=nr_i>>4u, c_in=nr_i&15u;
                const uint dx=slot%4u, dy=slot/4u;
                const uint ipx=min((4u*tx+dx)/2u,pc.blend_itiles_x*4u-1u);
                const uint ipy=min((4u*ty+dy)/2u,pc.blend_itiles_y*4u-1u);
                const uint itile=(ipy/4u)*pc.blend_itiles_x+ipx/4u;
                const uint islot=(ipy%4u)*4u+ipx%4u;
                const uint ch=uint(k)*16u+c_in;
#ifdef NR_FUSED_UPS_PROJECT
                const uint local_slot=((q>>1u)*2u+dy/2u)*4u+(q&1u)*2u+dx/2u;
                NR_F16 pv=NR_UPS_ONE(uint(k)*256u+local_slot*16u+c_in);
#else
                NR_F16 pv=act_f16[pc.blend_p_off+(itile*uint(NR_CF)+uint(k))*256u+islot*16u+c_in];
#endif
                NR_F16 sv=NR_F16(act_e4m3[pc.blend_s_off+(stile*uint(NR_CF)+uint(k))*256u+slot*16u+c_in]);
                NR_F16 sp=NR_F16(sv*wgt_f16[pc.blend_g_off+ch]);
                wave_lds[wave][nr_i]=NR_F16(pv+sp);
            }
            subgroupBarrier();
            NR_LOAD_ACC_COL(x_acc[m][k],wave_lds[wave],0u,16u);
            subgroupBarrier();
#elif defined(NR_FUSED_POST_BLEND)
            const uint q=(tok0+uint(m)*16u)/16u;
            const uint tx=uint(clamp(2*int(nr_wx)+pc.shift+int(q&1u),0,int(pc.tiles_x)-1));
            const uint ty=uint(clamp(2*int(nr_wy)+pc.shift_y+int(q>>1u),0,int(pc.tiles_y)-1));
            const uint stw=pc.blend_stiles_x!=0u?pc.blend_stiles_x:pc.blend_tiles_x;
            const uint stile=ty*stw+tx;
            for(uint nr_i=lane;nr_i<256u;nr_i+=32u) {
                const uint slot=nr_i>>4u, c_in=nr_i&15u;
                const uint dx=slot%4u, dy=slot/4u;
                const uint ipx=min((4u*tx+dx)/2u,pc.blend_itiles_x*4u-1u);
                const uint ipy=min((4u*ty+dy)/2u,pc.blend_itiles_y*4u-1u);
                const uint itile=(ipy/4u)*pc.blend_itiles_x+ipx/4u;
                const uint islot=(ipy%4u)*4u+ipx%4u;
                const uint ch=uint(k)*16u+c_in;
                const NR_F16 pv=NR_F16(act_e4m3[pc.blend_p_off+(itile*uint(NR_CF)+uint(k))*256u+islot*16u+c_in]);
                const NR_F16 sv=NR_F16(act_e4m3[pc.blend_s_off+(stile*uint(NR_CF)+uint(k))*256u+slot*16u+c_in]);
                const NR_F16 mp=NR_F16(pv*wgt_f16[pc.blend_g_off+uint(NR_C)+ch]);
                const NR_F16 sp=NR_F16(sv*wgt_f16[pc.blend_g_off+ch]);
                wave_lds[wave][nr_i]=NR_F16(mp+sp);
            }
            subgroupBarrier();
            NR_LOAD_ACC_COL(x_acc[m][k],wave_lds[wave],0u,16u);
            subgroupBarrier();
#else
            NR_LOAD_ACC_COL(x_acc[m][k], act_f16, tbase[m] + uint(k) * 256u, 16u);
#endif
#if NR_OOB_BRANCH
#if NR_PRE_FULL & 64
            [[dont_flatten]] if(pc.tiles_x == 0u)
#else
            [[dont_flatten]] if(nr_tile_oob((tok0+uint(m)*16u)/16u))
#endif
                x_acc[m][k]=NR_FRAG_ACC16(0.0hf);
#else
            if(nr_tile_oob((tok0+uint(m)*16u)/16u)) x_acc[m][k]=NR_FRAG_ACC16(0.0hf);
#endif
            NR_FRAG_E4M3 xtmp;
            for (int j=0;j<8;j+=2) {
                fe4m3vec2 q=NR_QP_XB(f16vec2(x_acc[m][k][j],x_acc[m][k][j+1]));
                xtmp[j]=q.x; xtmp[j+1]=q.y;
            }
            NR_STAGE_ACC_TO_B_ROW(xb[m][k], wave_lds[wave], 0u, xtmp);
#else
            NR_LOAD_B_ACT(xb[m][k], tbase[m] + uint(k) * 256u, 16u);
            NR_LOAD_ACC_COL(x_acc[m][k], act_e4m3, tbase[m] + uint(k) * 256u, 16u);
#if NR_IMAGE
            if (nr_tile_oob((tok0 + uint(m) * 16u) / 16u)) {
                xb[m][k] = NR_FRAG_B(0.0);
                x_acc[m][k] = NR_FRAG_ACC16(0.0hf);
            }
#endif
#endif
        }
#endif
#if NR_F16_MMA
    NR_FRAG_B16 xb16[NR_MF][NR_CF];
    for (int m = 0; m < NR_MF; ++m)
        for (int k = 0; k < NR_CF; ++k)
            for (int j = 0; j < xb16[m][k].length(); ++j) xb16[m][k][j] = xb[m][k][j];
#define NR_XB_MMA(m, k) xb16[m][k]
#else
#define NR_XB_MMA(m, k) xb[m][k]
#endif

#if NR_HEADS > 1
    // Expand and middle are fused **per group**, because the middle is block
    // diagonal: output group g reduces only hidden group g. Computing the whole
    // hidden first would hold H/16 operand fragments live - 64 of them, 128
    // VGPRs, at C=256 - where one group at a time holds (H/heads)/16, which is
    // 8 at every width.
#if NR_HWAVES
    {
        const int g = nrhw_h;           // the wave's own group, and only it
#else
    NR_FRAG_B mq[NR_MF][NR_CF];
    for (int g = 0; g < NR_HEADS; ++g) {
#endif
        NR_FRAG_B eqg[NR_MF][NR_HGF];
#if NR_HWAVES
#ifndef NR_EXPAND_GROUP
#define NR_EXPAND_GROUP 2
#endif
#if NR_EXPAND_GROUP != 2 && NR_EXPAND_GROUP != 4
#error "NR_EXPAND_GROUP must be 2 or 4"
#endif
#if (NR_HGF % NR_EXPAND_GROUP) != 0
#error "NR_EXPAND_GROUP must divide the hidden-fragment count per head"
#endif
        // Four rows reuse each LDS fragment twice as much as the paired
        // form described below. Both remain at 192 VGPRs / 8 subgroups per
        // SIMD on Mesa 26.2.2, with no scratch; each MMA keeps its k order.
        // **Two weight rows a k step, so each B fragment feeds two MMAs.**
        // With one row at a time every one of this stage's 512 MMAs takes its
        // own `ds_load_b64` out of lds_x - the token split reads x out of
        // registers sixty-four times and this read it once per product, which
        // at 256 B of B fragment per ~8-cycle MMA is the WGP's whole 128 B/clk
        // of LDS. Processing h in pairs halves the loads: 4 loads and 8 MMAs a
        // k step where it was 4 and 4. The accumulators double to 8 (64 VGPRs).
        // Same k order into each accumulator, so the arithmetic is unchanged.
#if NR_ESPLIT
        // Windows (LLPC) NR_ESPLIT: the expansion over the token fragments in two halves, half the
        // accumulators live (LLVM hoists every k step's loads ahead of the first WMMA, so this was
        // the register peak of the DS runs). Each accumulator sees the same k order; the weight
        // pairs are read once a half.
        for (int h = 0; h < NR_HGF; h += NR_EXPAND_GROUP) {
        for (int mh = 0; mh < NR_MF; mh += NR_MF / 2) {
            NR_ACCF a[NR_EXPAND_GROUP][NR_MF];
            for (int p = 0; p < NR_EXPAND_GROUP; ++p)
                for (int m = mh; m < mh + NR_MF / 2; ++m) a[p][m] = NR_ACCZERO;
            for (int k = 0; k < NR_CF; ++k) {
                NR_FRAG_B xbk[NR_MF];
                for (int m = mh; m < mh + NR_MF / 2; ++m)
                    NR_LOAD_B(xbk[m], lds_x, NR_LXB_
                              uint(m * NR_CF + k) * 256u + NR_OPQ(1u + uint(h)), 16u);
#if defined(NR_PACKED_EXPAND)
#if NR_ACC_F16 != 0 || NR_F16_MMA
#error "paired expansion weights require FP32 with FP8 operands"
#endif
                for(int p=0;p<NR_EXPAND_GROUP;p+=2) {
                    const uint q=pc.e_off/4u + uint((g*NR_HGF+h+p)/2)*uint(NR_CF)*128u
                        + uint(k)*128u + lane*4u;
                    NR_OPA wf0,wf1;
                    { NR_WPAIR_FILL2S(wf0,wf1,q,1) }
                    for(int m=mh;m<mh+NR_MF/2;++m) NR_MG(m) NR_MMA(a[p][m],wf0,xbk[m]);
                    for(int m=mh;m<mh+NR_MF/2;++m) NR_MG(m) NR_MMA(a[p+1][m],wf1,xbk[m]);
                }
#else
                for (int p = 0; p < NR_EXPAND_GROUP; ++p) {
                    NR_OPA wf;
                    NR_LOAD_WA(wf,
                              NR_TILE(pc.e_off, uint(g * NR_HGF + h + p) * 16u,
                                      uint(k) * 16u, uint(NR_C)), 16u);
                    for (int m = mh; m < mh + NR_MF / 2; ++m) NR_MMA(a[p][m], wf, xbk[m]);
                }
#endif
                if (NR_ACC_F16 > 0 && (k + 1) % NR_ACC_F16 == 0)
                    for (int p = 0; p < NR_EXPAND_GROUP; ++p)
                        for (int m = mh; m < mh + NR_MF / 2; ++m) NR_RND(a[p][m])
            }
            for (int p = 0; p < NR_EXPAND_GROUP; ++p)
            for (int m = mh; m < mh + NR_MF / 2; ++m) NR_MG(m) {
                NR_FRAG_E4M3 eq_tmp;
#if NR_ACT_F32
                for (int c = 0; c < 8; c += 2) {
                    const fe4m3vec2 qp = nr_quant_pair32(vec2(
                        NR_ACTP(a[p][m][c], c), NR_ACTP_B(a[p][m][c + 1], c + 1)));
                    eq_tmp[c] = qp.x; eq_tmp[c + 1] = qp.y;
                }
#else
                for (int c = 0; c < 8; c += 2) {
                    const f16vec2 v = nr_act2(NR_N2_EQ(a[p][m][c], a[p][m][c + 1]));
                    fe4m3vec2 qp = nr_quant_pair(v);
                    eq_tmp[c] = qp.x; eq_tmp[c + 1] = qp.y;
                }
#endif
                // lds_y is dead during expand until middle writes it after barrier() below.
                NR_STAGE_ACC_TO_B_ROW(eqg[m][h + p], lds_y, NR_SCR_OFF, eq_tmp);
            }
        }
        }
#else
        for (int h = 0; h < NR_HGF; h += NR_EXPAND_GROUP) {
            NR_ACCF a[NR_EXPAND_GROUP][NR_MF];
            for (int p = 0; p < NR_EXPAND_GROUP; ++p)
                for (int m = 0; m < NR_MF; ++m) a[p][m] = NR_ACCZERO;
            for (int k = 0; k < NR_CF; ++k) {
                NR_FRAG_B xbk[NR_MF];
                for (int m = 0; m < NR_MF; ++m)
                    NR_LOAD_B(xbk[m], lds_x, NR_LXB_
                              uint(m * NR_CF + k) * 256u + NR_OPQ(1u + uint(h)), 16u);
#if defined(NR_PACKED_EXPAND)
#if NR_ACC_F16 != 0 || NR_F16_MMA
#error "paired expansion weights require FP32 with FP8 operands"
#endif
                for(int p=0;p<NR_EXPAND_GROUP;p+=2) {
                    const uint q=pc.e_off/4u + uint((g*NR_HGF+h+p)/2)*uint(NR_CF)*128u
                        + uint(k)*128u + lane*4u;
                    NR_OPA wf0,wf1;
                    { NR_WPAIR_FILL2S(wf0,wf1,q,1) }
                    for(int m=0;m<NR_MF;++m) NR_MG(m) NR_MMA(a[p][m],wf0,xbk[m]);
                    for(int m=0;m<NR_MF;++m) NR_MG(m) NR_MMA(a[p+1][m],wf1,xbk[m]);
                }
#else
                for (int p = 0; p < NR_EXPAND_GROUP; ++p) {
                    NR_OPA wf;
                    NR_LOAD_WA(wf,
                              NR_TILE(pc.e_off, uint(g * NR_HGF + h + p) * 16u,
                                      uint(k) * 16u, uint(NR_C)), 16u);
                    for (int m = 0; m < NR_MF; ++m) NR_MMA(a[p][m], wf, xbk[m]);
                }
#endif
                if (NR_ACC_F16 > 0 && (k + 1) % NR_ACC_F16 == 0)
                    for (int p = 0; p < NR_EXPAND_GROUP; ++p)
                        for (int m = 0; m < NR_MF; ++m) NR_RND(a[p][m])
            }
            for (int p = 0; p < NR_EXPAND_GROUP; ++p)
            for (int m = 0; m < NR_MF; ++m) NR_MG(m) {
                NR_FRAG_E4M3 eq_tmp;
#if NR_ACT_F32
                for (int c = 0; c < 8; c += 2) {
                    const fe4m3vec2 qp = nr_quant_pair32(vec2(
                        NR_ACTP(a[p][m][c], c), NR_ACTP_B(a[p][m][c + 1], c + 1)));
                    eq_tmp[c] = qp.x; eq_tmp[c + 1] = qp.y;
                }
#else
                for (int c = 0; c < 8; c += 2) {
                    const f16vec2 v = nr_act2(NR_N2_EQ(a[p][m][c], a[p][m][c + 1]));
                    fe4m3vec2 qp = nr_quant_pair(v);
                    eq_tmp[c] = qp.x; eq_tmp[c + 1] = qp.y;
                }
#endif
                NR_STAGE_ACC_TO_B_ROW(eqg[m][h + p], lds_y, NR_SCR_OFF, eq_tmp);
            }
        }
#endif
#else
        for (int h = 0; h < NR_HGF; ++h) {
            NR_ACCF a[NR_MF];
            for (int m = 0; m < NR_MF; ++m) a[m] = NR_ACCZERO;
            for (int k = 0; k < NR_CF; ++k) {
#if NR_HWAVES
                NR_FRAG_B xbk[NR_MF];
                for (int m = 0; m < NR_MF; ++m)
                    NR_LOAD_B(xbk[m], lds_x, NR_LXB_ uint(m * NR_CF + k) * 256u, 16u);
#endif
                // One weight fragment, NR_MF products: the point of widening M.
                NR_OPA wf;
                NR_LOAD_WA(wf,
                          NR_TILE(pc.e_off, uint(g * NR_HGF + h) * 16u, uint(k) * 16u,
                                  uint(NR_C)), 16u);
                for (int m = 0; m < NR_MF; ++m) NR_MMA(a[m], wf, NR_XB(m, k));
                if (NR_ACC_F16 > 0 && (k + 1) % NR_ACC_F16 == 0)
                    for (int m = 0; m < NR_MF; ++m) NR_RND(a[m])
            }
            for (int m = 0; m < NR_MF; ++m) {
                NR_FRAG_E4M3 eq_tmp;
#if NR_ACT_F32
                for (int c = 0; c < 8; c += 2) {
                    const fe4m3vec2 qp = nr_quant_pair32(vec2(
                        NR_ACTP(a[m][c], c), NR_ACTP_B(a[m][c + 1], c + 1)));
                    eq_tmp[c] = qp.x; eq_tmp[c + 1] = qp.y;
                }
#else
                for (int c = 0; c < 8; c += 2) {
                    const f16vec2 v = nr_act2(NR_N2_EQ(a[m][c], a[m][c + 1]));
                    fe4m3vec2 qp = nr_quant_pair(v);
                    eq_tmp[c] = qp.x; eq_tmp[c + 1] = qp.y;
                }
#endif
                NR_STAGE_ACC_TO_B_ROW(eqg[m][h], lds_y, NR_SCR_OFF, eq_tmp);
            }
        }
#endif
#if NR_HWAVES
        barrier(); // Retire wave-local expand scratch in lds_y before middle stores mqf into lds_y.
#endif
#if (NR_PACKED_DENSE & 1) && NR_HWAVES
#if NR_DF != 2 || NR_ACC_F16 != 0 || NR_F16_MMA
#error "paired dense weights require the FP32 head-split path"
#endif
        NR_ACCF nr_mid_acc[NR_DF][NR_MF];
        for(int n=0;n<NR_DF;++n) for(int m=0;m<NR_MF;++m) nr_mid_acc[n][m]=NR_ACCZERO;
        for(int k=0;k<NR_HGF;++k) {
            NR_OPA wf0,wf1;
            NR_WEIGHT_PAIR_S(wf0,wf1,pc.mid_off,uint(g*NR_DF),uint(k),uint(NR_HGF),2)
            for(int m=0;m<NR_MF;++m) NR_MG(m) NR_MMA(nr_mid_acc[0][m],wf0,eqg[m][k]);
            for(int m=0;m<NR_MF;++m) NR_MG(m) NR_MMA(nr_mid_acc[1][m],wf1,eqg[m][k]);
        }
#endif
        // This group's output channels are [g*hd, (g+1)*hd), which is NR_DF
        // fragments. No activation here - the host applies none between middle
        // and contract, only the quantisation any MMA operand needs.
        for (int n = 0; n < NR_DF; ++n) {
            const int nf = g * NR_DF + n;
#if NR_HWAVES
            NR_FRAG_E4M3 mqf[NR_MF];
#define NR_MQ(m, nf) mqf[m]
#else
#define NR_MQ(m, nf) mq[m][nf]
#endif
#if (NR_PACKED_DENSE & 1) && NR_HWAVES
            NR_ACCF a[NR_MF];
            for(int m=0;m<NR_MF;++m) a[m]=nr_mid_acc[n][m];
#else
            NR_ACCF a[NR_MF];
            for (int m = 0; m < NR_MF; ++m) a[m] = NR_ACCZERO;
            for (int k = 0; k < NR_HGF; ++k) {
                NR_OPA wf;
                NR_LOAD_WA(wf,
                          NR_TILE(pc.mid_off, uint(nf) * 16u, uint(k) * 16u,
                                  uint(NR_HG)), 16u);
                for (int m = 0; m < NR_MF; ++m) NR_MMA(a[m], wf, eqg[m][k]);
                if (NR_ACC_F16 > 0 && (k + 1) % NR_ACC_F16 == 0)
                    for (int m = 0; m < NR_MF; ++m) NR_RND(a[m])
            }
#endif
            for (int m = 0; m < NR_MF; ++m) NR_MG(m)
#if NR_QBATCH_ON
            {
#define NR_QV_M(c) f16vec2(NR_F16(a[m][c]), NR_F16(a[m][(c) + 1]))
                NR_QRUN8(NR_MQ(m, nf), NR_QV_M)
#undef NR_QV_M
            }
#elif NR_QUANT_PAIRED
                for (int c = 0; c < 8; c += 2) {
                    fe4m3vec2 qp = nr_quant_pair(f16vec2(
                        NR_F16(a[m][c]),
                        NR_F16(a[m][c + 1])));
                    NR_MQ(m, nf)[c] = qp.x;
                    NR_MQ(m, nf)[c + 1] = qp.y;
                }
#else
                for (int c = 0; c < 8; ++c) NR_MQ(m, nf)[c] = nr_quant_e4m3(NR_F16(a[m][c]));
#endif
#if NR_HWAVES
            for (int m = 0; m < NR_MF; ++m) NR_MG(m)
                NR_STORE_ACC_COL(mqf[m], lds_y, NR_LXB_ uint(m * NR_CF + nf) * 256u, 16u);
#endif
        }
    }
#if NR_HWAVES
    barrier();                          // the middle output is now everyone's
#define NR_CT_SRC(m, k) ctk[m]
#else
#define NR_CT_SRC(m, k) mq[m][k]
#endif
#else
#if NR_STREAM_C32
#if NR_ACC_F16 != 0 || NR_F16_MMA || !NR_PTX_ACC || !NR_NATIVE_RESIDUAL || NR_ABLATE_RESID || NR_WPF
#error "streaming C32 MLP requires the default FP32 residual path"
#endif
    // Consume each hidden fragment immediately. Keep the contraction's FP32
    // accumulators instead of all eight quantized hidden fragments. Every
    // contraction still visits hidden fragments in ascending order.
    NR_ACCF stream_contract[NR_CF][NR_MF];
    for(int n=0;n<NR_CF;++n) {
        for(uint nr_i=lane;nr_i<256u;nr_i+=32u)
            wave_lds[wave][nr_i]=NR_F16(wgt_f32[pc.rs_off+uint(n)*16u+(nr_i>>4u)]);
        subgroupBarrier();
        NR_FRAG_ACC16 rs_acc;
        NR_LOAD_ACC(rs_acc,wave_lds[wave],0u,16u);
        subgroupBarrier();
        for(int m=0;m<NR_MF;++m)
            for(int c=0;c<8;++c) {
                const f16vec2 x=f16vec2(x_acc[m][n][c],NR_F16(0.0));
                const NR_F16 residual=NR_F16(x.x*rs_acc[c]);
                stream_contract[n][m][c]=float(residual);
            }
    }
    NR_OPB stream_eq[NR_MF];
#define NR_EQ(m,h) stream_eq[m]
#else
    NR_OPB eq[NR_MF][NR_HF];
#define NR_EQ(m,h) eq[m][h]
#endif
#if NR_WPF
    // Flat over (h, k): NR_HF * NR_CF weight tiles of the expand.
#define NR_WPF_E_TOT (NR_HF * NR_CF)
#define NR_WPF_E_ADDR(i) NR_TILE(pc.e_off, uint((i) / NR_CF) * 16u,           \
                                 uint((i) % NR_CF) * 16u, uint(NR_C))
    NR_OPA wpe[NR_WPF_SLOTS];
    NR_WPF_PRIME(wpe, NR_WPF_E_TOT, NR_WPF_E_ADDR)
#endif
    for (int h = 0; h < NR_HF; ++h) {
        NR_ACCF a[NR_MF];
        for (int m = 0; m < NR_MF; ++m) a[m] = NR_ACCZERO;
        for (int k = 0; k < NR_CF; ++k) {
#if NR_WPF
            NR_WPF_STEP(wpe, h * NR_CF + k, NR_WPF_E_TOT, NR_WPF_E_ADDR)
#define NR_WPF_WF_E NR_WPF_AT(wpe, h * NR_CF + k)
#else
            NR_OPA wf;
            NR_C32_WEIGHT(wf,pc.e_off,uint(h),uint(k),uint(NR_CF));
#define NR_WPF_WF_E wf
#endif
            for (int m = 0; m < NR_MF; ++m) NR_MG(m) NR_MMA(a[m], NR_WPF_WF_E, NR_XB_MMA(m, k));
            if (NR_ACC_F16 > 0 && (k + 1) % NR_ACC_F16 == 0)
                for (int m = 0; m < NR_MF; ++m) NR_RND(a[m])
        }
        for (int m = 0; m < NR_MF; ++m) NR_MG(m) {
            NR_FRAG_E4M3 eq_tmp;
#if NR_ACT_F32
            for (int c = 0; c < 8; c += 2) {
                const fe4m3vec2 qp = nr_quant_pair32(vec2(
                    NR_ACTP(a[m][c], c), NR_ACTP_B(a[m][c + 1], c + 1)));
                eq_tmp[c] = qp.x; eq_tmp[c + 1] = qp.y;
            }
#else
            for (int c = 0; c < 8; c += 2) {
                const f16vec2 v = nr_act2(NR_N2_EQ(a[m][c], a[m][c + 1]));
                fe4m3vec2 qp = nr_quant_pair(v);
                eq_tmp[c] = qp.x; eq_tmp[c + 1] = qp.y;
            }
#endif
            NR_STAGE_ACC_TO_B_ROW(NR_EQ(m, h), wave_lds[wave], 0u, eq_tmp);
        }
#if NR_STREAM_C32
        for(int n=0;n<NR_CF;++n) {
            NR_OPA cw;
            NR_C32_WEIGHT(cw,pc.ct_off,uint(n),uint(h),uint(NR_HF));
            for(int m=0;m<NR_MF;++m) NR_MMA(stream_contract[n][m],cw,stream_eq[m]);
        }
#endif
    }
#define NR_CT_SRC(m, k) NR_EQ(m,k)
#endif

#if NR_ACTIVATION_LUT && NR_C == 32
    barrier(); // All lookup readers retire before K/V overwrite the table.
#endif
    // ---- stage 2: y = Ct . q(e or m) + rs * x -----------------------------
    NR_PROF_STAGE(2)
#if NR_HWAVES
    // **No `yq` array at all.** The rows this wave owns go into `lds_x` at the
    // end of stage 2 and the output projection reloads them from there, so the
    // only copy alive is `yqw`, born and dead inside one iteration. (Holding
    // even the four fragments of this wave's rows - indexed by the *local* row
    // `nn`, because a coopmat array indexed by anything the compiler cannot
    // fold goes to scratch - was 16 VGPRs live from stage 2 to stage 6, and
    // those were the 15 ACO spilled.)
#define NR_YN nn
#define NR_QKVA(m, r) qkv[m][r]
#else
    NR_OPB        yq[NR_MF][NR_CF];     // the quantised value, for QKV
#if NR_V_SWAP
    NR_OPA        yqa[NR_MF][NR_CF];    // The same bytes as V's A operand
#endif
#define NR_YN n
#define NR_QKV_SRC(m, k) yq[m][k]
#define NR_QKVA(m, r) qkv[r]
#endif
#if NR_HWAVES
#define NR_YQ(m, n) yqw[m]
#else
#define NR_YQ(m, n) yq[m][NR_YN]
#endif
#if NR_HEADS > 1
    // At heads > 1 the MLP residual is requantised, so the value the attention
    // skip adds back *is* the quantised one - there is nothing wide to keep.
    // Holding it separately costs 64 VGPRs of long-lived state at C=256, which
    // is where the widest level was losing its occupancy.
#if NR_HWAVES
    // Reloaded from `lds_x` in the output projection as `y_acc`.
#define NR_Y(m, n, c) float(y_acc[m][c])
#else
    NR_FRAG_ACC16 y_stage2[NR_MF][NR_CF];
#define NR_Y(m, n, c) float(y_stage2[m][n][c])
#endif
#else
#if NR_Q32_STAGE
    // Windows: kept in f32. RADV's NIR deletes the f32 -> f16 -> f32 round trip of every use,
    // so linux/ never rounded it; LLPC keeps it (two converts a value). f32 >= native precision.
    float yh[NR_MF][NR_CF][8];
#else
    NR_FRAG_ACC16 yh[NR_MF][NR_CF];     // ... and the wide one, for the skip
#endif
#define NR_Y(m, n, c) float(yh[m][n][c])
#endif
#if NR_WPF
    // Flat over (n, k): NR_CF * NR_KCF weight tiles of the contract.
#define NR_WPF_CT_TOT (NR_CF * NR_KCF)
#define NR_WPF_CT_ADDR(i) NR_TILE(pc.ct_off, uint((i) / NR_KCF) * 16u,        \
                                  uint((i) % NR_KCF) * 16u, uint(NR_KCF * 16))
    NR_OPA wpct[NR_WPF_SLOTS];
    NR_WPF_PRIME(wpct, NR_WPF_CT_TOT, NR_WPF_CT_ADDR)
#endif
#if (NR_PACKED_DENSE & 2) && NR_HWAVES
#error "packed dense weights require the FP8 RDNA4 path"
#endif
#if NR_HWAVES
    for (int nn = 0; nn < NR_DF; ++nn) {
        const int n = nrhw_h * NR_DF + nn;
        NR_FRAG_ACC16 x_acc_w[NR_MF];
        for (int m = 0; m < NR_MF; ++m)
            NR_LOAD_ACC_COL(x_acc_w[m], lds_x, NR_LXB_
                            uint(m * NR_CF + n) * 256u + NR_OPQ(64u), 16u);
        subgroupBarrier();
        const uint rs_scr = NR_LXB_ uint(n) * 256u;
        for (uint nr_i = lane; nr_i < 256u; nr_i += 32u)
            lds_x[rs_scr + nr_i] = NR_F16(wgt_f32[pc.rs_off + uint(n) * 16u + (nr_i >> 4u)]);
        subgroupBarrier();
        NR_FRAG_ACC16 rs_acc;
        NR_LOAD_ACC(rs_acc, lds_x, rs_scr, 16u);
        subgroupBarrier();
#define NR_XACC(m, n) x_acc_w[m]
#else
    for (int n = 0; n < NR_CF; ++n) {
        for (uint nr_i = lane; nr_i < 256u; nr_i += 32u)
            wave_lds[wave][nr_i] = NR_F16(wgt_f32[pc.rs_off + uint(n) * 16u + (nr_i >> 4u)]);
        subgroupBarrier();
        NR_FRAG_ACC16 rs_acc;
        NR_LOAD_ACC(rs_acc, wave_lds[wave], 0u, 16u);
        subgroupBarrier();
#define NR_XACC(m, n) x_acc[m][n]
#endif
#if NR_STREAM_C32
        NR_ACCF a[NR_MF];
        for(int m=0;m<NR_MF;++m) a[m]=stream_contract[n][m];
#else
        NR_ACCF a[NR_MF];
        for (int m = 0; m < NR_MF; ++m) a[m] = NR_ACCZERO;
#if NR_PTX_ACC
        for (int m = 0; m < NR_MF; ++m) for (int c = 0; c < 8; ++c) {
#if NR_ABLATE_RESID
            const NR_F16 residual = NR_F16(0.0);
#else
            const NR_F16 residual = NR_F16(NR_F16(NR_XACC(m, n)[c]) * rs_acc[c]);
#endif
#if NR_F16_MMA
            a[m][c] = residual;
#else
            a[m][c] = float(residual);
#endif
        }
#endif
        for (int k = 0; k < NR_KCF; ++k) {
#if NR_HWAVES
            NR_FRAG_B ctk[NR_MF];
            for (int m = 0; m < NR_MF; ++m)
                NR_LOAD_B(ctk[m], lds_y, NR_LXB_
                          uint(m * NR_CF + k) * 256u + NR_OPQ(1u + uint(nn)), 16u);
#endif
#if NR_WPF
            NR_WPF_STEP(wpct, n * NR_KCF + k, NR_WPF_CT_TOT, NR_WPF_CT_ADDR)
#define NR_WPF_WF_CT NR_WPF_AT(wpct, n * NR_KCF + k)
#else
            NR_OPA wf;
            NR_C32_WEIGHT(wf,pc.ct_off,uint(n),uint(k),uint(NR_KCF));
#define NR_WPF_WF_CT wf
#endif
            for (int m = 0; m < NR_MF; ++m) NR_MG(m) NR_MMA(a[m], NR_WPF_WF_CT, NR_CT_SRC(m, k));
            if (NR_ACC_F16 > 0 && (k + 1) % NR_ACC_F16 == 0)
                for (int m = 0; m < NR_MF; ++m) NR_RND(a[m])
        }
#endif
        for (int m = 0; m < NR_MF; ++m) NR_MG(m) {
            NR_FRAG_E4M3 yq_acc;
            for (int c = 0; c < 8; ++c) {
#if NR_PTX_ACC
                const NR_ACC_SCALAR v = a[m][c];
#else
                const NR_F16 residual = NR_F16(NR_F16(NR_XACC(m, n)[c]) * rs_acc[c]);
                const float v = float(NR_F16(NR_F16(a[m][c]) + residual));
#endif
                yq_acc[c] = nr_quant_e4m3(NR_F16(v));
#if NR_HEADS > 1 && !NR_HWAVES
                y_stage2[m][n][c] = yq_acc[c];
#elif NR_HEADS == 1 && NR_Q32_STAGE
                yh[m][n][c] = v;
#elif NR_HEADS == 1
                yh[m][n][c] = NR_F16(v);
#endif
            }
#if NR_HWAVES
            NR_STORE_ACC_COL(yq_acc, lds_x, NR_LXB_ uint(m * NR_CF + n) * 256u, 16u);
#else
#if NR_V_SWAP
#error "NR_V_SWAP requires RDNA4 FP8"
#endif
            NR_STAGE_ACC_TO_B_ROW(NR_YQ(m, n), wave_lds[wave], 0u, yq_acc);
#endif
        }
#undef NR_XACC
    }
#if NR_HWAVES
    barrier();                          // y is now everyone's; lds_y is free
#endif

#if NR_DUMP == 1
    // The post-MLP-residual value, so a wrong MLP and a wrong attention cannot
    // be confused. Stored ColumnMajor: the array is [token][channel].
    for (int m = 0; m < NR_MF; ++m) for (int n = 0; n < NR_CF; ++n) {
        NR_FRAG_E4M3 d;
#if NR_HWAVES && NR_HEADS > 1
        NR_LOAD_ACC_COL(d, lds_x, NR_LXB_ uint(m * NR_CF + n) * 256u, 16u);
#else
        for (int c = 0; c < 8; ++c) d[c] = nr_quant_e4m3(NR_F16(NR_Y(m, n, c)));
#endif
        NR_STORE_ACT_COL(d, pc.o_off + wbase
                         + (tok0 + uint(m) * 16u) * uint(NR_C) + uint(n) * 16u, uint(NR_C));
    }
    return;
#endif

    // ---- stages 3 to 5: QKV, attention and context, one head at a time ---
    NR_PROF_STAGE(3)
    // The QKV rows are grouped **per head**, [Q|K|V] each, not [all Q][all K]
    // [all V]: the host reduces from `g * 3 * hd`. The two orders coincide at
    // one head, which is why C=32 could not tell them apart and C=64 scored
    // 42.5% until this was found.
#if NR_HWAVES
    {
        const int hh = nrhw_h;
#else
    NR_OPB cq[NR_MF][NR_CF];
    for (int hh = 0; hh < NR_HEADS; ++hh) {
#endif
#if NR_K_REGS
        NR_QK_OPA kreg[NR_MF][NR_DF];
#endif
#if NR_V_REGS
        NR_PV_OPA vreg[NR_DF][NR_MF];
#endif
        const NR_F16 hscale = NR_F16(wgt_f32[pc.s_off + uint(hh)]);
        NR_QK_OPB qb[NR_MF][NR_DF];
#if NR_HWAVES
#if !NR_PACKED_SWIN_MATH || !NR_QUANT_PAIRED || NR_ABLATE_NORM || NR_NORM_LATE_SHUFFLE
#error "NR_HWAVES's QKV implements the shipping paired-quant path only; NR_ABLATE_NORM and NR_NORM_LATE_SHUFFLE are diagnostics it does not carry"
#endif
#if NR_V_SWAP
#error "NR_V_SWAP requires RDNA4 FP8"
#endif
        NR_OPB pb[NR_MF][NR_JF];
        {
#ifndef NR_QK_TOGETHER
#define NR_QK_TOGETHER 0
#endif
#if NR_QK_TOGETHER != 0 && NR_QK_TOGETHER != 1
#error "NR_QK_TOGETHER must be 0 or 1"
#endif
#define NR_QK_ROWS ((1 + NR_QK_TOGETHER) * NR_DF)
            NR_ACCF acc[NR_MF][NR_QK_ROWS];
            // ---- pass Q: rows [hh*3*NR_DF, +NR_DF) ----
            for (int m = 0; m < NR_MF; ++m)
                for (int d = 0; d < NR_QK_ROWS; ++d) acc[m][d] = NR_ACCZERO;
            for (int k = 0; k < NR_CF; ++k) {
                NR_FRAG_B yk[NR_MF];
                for (int m = 0; m < NR_MF; ++m)
                    NR_LOAD_B(yk[m], lds_x, NR_LXB_
                              uint(m * NR_CF + k) * 256u + NR_OPQ(128u), 16u);
#if defined(NR_PACKED_QKV)
#if NR_ACC_F16 != 0 || NR_QK_TOGETHER != 1 || NR_DF != 2
#error "paired QKV weights require the FP32 Q/K-together head-split path"
#endif
                for(int r=0;r<NR_QK_ROWS;r+=2) {
                    NR_OPA wf0,wf1;
                    NR_WEIGHT_PAIR_S(wf0,wf1,pc.qkv_off,uint(hh*3*NR_DF+0+r),uint(k),uint(NR_CF),8)
                    for(int m=0;m<NR_MF;++m) NR_MGA(m) NR_MMA(acc[m][r],wf0,yk[m]);
                    for(int m=0;m<NR_MF;++m) NR_MGA(m) NR_MMA(acc[m][r+1],wf1,yk[m]);
                }
#else
                for (int r = 0; r < NR_QK_ROWS; ++r) {
                    NR_OPA wf;
                    NR_C32_WEIGHT(wf,pc.qkv_off,uint(hh*3*NR_DF+r),uint(k),uint(NR_CF));
                    for (int m = 0; m < NR_MF; ++m) NR_MMA(acc[m][r], wf, yk[m]);
                }
#endif
                if (NR_ACC_F16 > 0 && (k + 1) % NR_ACC_F16 == 0)
                    for (int m = 0; m < NR_MF; ++m)
                        for (int r = 0; r < NR_QK_ROWS; ++r) NR_RND(acc[m][r])
                NR_KFENCE(8)
            }
            for (int m = 0; m < NR_MF; ++m) NR_MGA(m) {
#if NR_NORM_F32
                float sqp[4];
                for (int i = 0; i < 4; ++i) sqp[i] = 0.0;
                for (int c = 0; c < 8; ++c)
                    for (int d = 0; d < NR_DF; ++d) {
                        const float q = acc[m][d][c];
                        sqp[c & 3] = fma(q, q, sqp[c & 3]);
                    }
#if NR_QK_SCALE_FAST == 3
                float sq = (sqp[0]+sqp[1])+(sqp[2]+sqp[3]);
                sq += subgroupShuffleXor(sq,16u);
                const float nq = inversesqrt(max(sq,0.000062));
#else
                f16vec2 sq = f16vec2(vec2((sqp[0] + sqp[1]) + (sqp[2] + sqp[3]), 0.0));
                sq = sq + unpackFloat2x16(subgroupShuffleXor(packFloat2x16(sq), 16u));
                const NR_F16 nq =
                    nr_norm_rsq(sq.x);
#endif
#else
                NR_F16 sq[8];
                for (int c = 0; c < 8; ++c) {
                    sq[c] = NR_F16(0.0);
                    for (int d = 0; d < NR_DF; ++d) {
                        const NR_F16 q = NR_F16(acc[m][d][c]);
                        sq[c] = NR_F16(sq[c] + NR_F16(q * q));
                    }
                }
                for (int c = 0; c < 8; c += 2) {
                    const f16vec2 o = unpackFloat2x16(subgroupShuffleXor(
                        packFloat2x16(f16vec2(sq[c], sq[c + 1])), 16u));
                    sq[c] = NR_F16(sq[c] + o.x);
                    sq[c + 1] = NR_F16(sq[c + 1] + o.y);
                }
                for (int stride = 4; stride > 0; stride /= 2)
                    for (int c = 0; c < stride; ++c)
                        sq[c] = NR_F16(sq[c] + sq[c + stride]);
                const NR_F16 nq =
                    nr_norm_rsq(sq[0]);
#endif
                for (int d = 0; d < NR_DF; ++d) {
                    NR_FRAG_ACC16 qtmp;
                    for (int c = 0; c < 8; c += 2) {
#if NR_QK_SCALE_FAST
                        fe4m3vec2 qp = nr_qscale_fast(vec2(acc[m][d][c],acc[m][d][c+1]),nq,hscale);
#else
                        f16vec2 qv = NR_N2_Q(acc[m][d][c], acc[m][d][c + 1]);
                        qv = (qv * f16vec2(nq)) * f16vec2(hscale);
                        fe4m3vec2 qp = nr_quant_pair(qv);
#endif
                        qtmp[c] = qp.x;
                        qtmp[c + 1] = qp.y;
                    }
                    NR_STAGE_ACC_TO_B_ROW(qb[m][d], NR_SCR_ARR, NR_SCR_OFF, qtmp);
                }
            }
#if !NR_QK_TOGETHER
            // ---- pass K: rows [hh*3*NR_DF + NR_DF, +NR_DF) ----
            for (int m = 0; m < NR_MF; ++m)
                for (int d = 0; d < NR_DF; ++d) acc[m][d] = NR_ACCZERO;
            for (int k = 0; k < NR_CF; ++k) {
                NR_FRAG_B yk[NR_MF];
                for (int m = 0; m < NR_MF; ++m)
                    NR_LOAD_B(yk[m], lds_x, NR_LXB_
                              uint(m * NR_CF + k) * 256u + NR_OPQ(129u), 16u);
                for (int r = 0; r < NR_DF; ++r) {
                    NR_OPA wf;
                    NR_LOAD_WA(wf,
                              NR_TILE(pc.qkv_off,
                                      uint(hh * 3 * NR_DF + NR_DF + r) * 16u,
                                      uint(k) * 16u, uint(NR_C)), 16u);
                    for (int m = 0; m < NR_MF; ++m) NR_MMA(acc[m][r], wf, yk[m]);
                }
                if (NR_ACC_F16 > 0 && (k + 1) % NR_ACC_F16 == 0)
                    for (int m = 0; m < NR_MF; ++m)
                        for (int r = 0; r < NR_DF; ++r) NR_RND(acc[m][r])
            }
#endif
            for (int m = 0; m < NR_MF; ++m) NR_MGK(m) {
#if NR_NORM_F32
                float skp[4];
                for (int i = 0; i < 4; ++i) skp[i] = 0.0;
                for (int c = 0; c < 8; ++c)
                    for (int d = 0; d < NR_DF; ++d) {
                        const float kk = acc[m][d + NR_QK_TOGETHER * NR_DF][c];
                        skp[c & 3] = fma(kk, kk, skp[c & 3]);
                    }
#if NR_QK_SCALE_FAST == 3
                float sk = (skp[0]+skp[1])+(skp[2]+skp[3]);
                sk += subgroupShuffleXor(sk,16u);
                const float nk = inversesqrt(max(sk,0.000062));
#else
                f16vec2 sk = f16vec2(vec2((skp[0] + skp[1]) + (skp[2] + skp[3]), 0.0));
                sk = sk + unpackFloat2x16(subgroupShuffleXor(packFloat2x16(sk), 16u));
                const NR_F16 nk =
                    nr_norm_rsq(sk.x);
#endif
#else
                NR_F16 sk[8];
                for (int c = 0; c < 8; ++c) {
                    sk[c] = NR_F16(0.0);
                    for (int d = 0; d < NR_DF; ++d) {
                        const NR_F16 kk = NR_F16(acc[m][d + NR_QK_TOGETHER * NR_DF][c]);
                        sk[c] = NR_F16(sk[c] + NR_F16(kk * kk));
                    }
                }
                for (int c = 0; c < 8; c += 2) {
                    const f16vec2 o = unpackFloat2x16(subgroupShuffleXor(
                        packFloat2x16(f16vec2(sk[c], sk[c + 1])), 16u));
                    sk[c] = NR_F16(sk[c] + o.x);
                    sk[c + 1] = NR_F16(sk[c + 1] + o.y);
                }
                for (int stride = 4; stride > 0; stride /= 2)
                    for (int c = 0; c < stride; ++c)
                        sk[c] = NR_F16(sk[c] + sk[c + stride]);
                const NR_F16 nk =
                    nr_norm_rsq(sk[0]);
#endif
                for (int d = 0; d < NR_DF; ++d) {
                    NR_FRAG_E4M3 kf;
                    for (int c = 0; c < 8; c += 2) {
#if NR_QK_SCALE_FAST
                        fe4m3vec2 qp = nr_kscale_fast(vec2(acc[m][d + NR_QK_TOGETHER * NR_DF][c],
                            acc[m][d + NR_QK_TOGETHER * NR_DF][c+1]),nk);
#else
                        f16vec2 kv = NR_N2_K(acc[m][d + NR_QK_TOGETHER * NR_DF][c],
                                             acc[m][d + NR_QK_TOGETHER * NR_DF][c + 1]);
                        fe4m3vec2 qp = nr_quant_pair(kv * f16vec2(nk));
#endif
                        kf[c] = qp.x;
                        kf[c + 1] = qp.y;
                    }
                    NR_STORE_ACC_COL(kf, NR_SCR_ARR, NR_SCR_OFF, 16u);
                    subgroupBarrier();
                    NR_LOAD_A(kreg[m][d], NR_SCR_ARR, NR_SCR_OFF, 16u);
                    subgroupBarrier();
                }
            }
        }
        NR_PROF_STAGE_LAST(4)
        for (int m = 0; m < NR_MF; ++m) NR_MGA(m) {
            f16vec2 pq2[NR_JF][4];
            NR_ACCF lg[NR_JF];
#if NR_BIAS_SEED
            for (int j = 0; j < NR_JF; ++j) lg[j] = nr_swin_bias_seed(uint(hh),uint(m),uint(j),tok0);
#else
            for (int j = 0; j < NR_JF; ++j) lg[j] = NR_ACCZERO;
#endif
            for (int d = 0; d < NR_DF; ++d)
                for (int j = 0; j < NR_JF; ++j) NR_MGJ(j) {
                    NR_QK_OPA kf = kreg[j][d];
                    NR_MMA(lg[j], kf, qb[m][d]);
                }
            for (int j = 0; j < NR_JF; ++j) {
#if !NR_BIAS_SEED
#if NR_SWIN_BIAS_F16
                NR_FRAG_ACC16 bhalf;
                NR_LOAD_ACC_COL(bhalf, wgt_f16,
                                pc.b_off + uint(hh) * uint(NR_WIN * NR_WIN)
                                + (tok0 + uint(m) * 16u) * uint(NR_WIN) + uint(j) * 16u,
                                uint(NR_WIN));
#if NR_ABLATE_BIAS
                NR_FRAG_ACC bf = NR_ACC_ZERO;
#else
                NR_FRAG_ACC bf = NR_FRAG_ACC(bhalf);
#endif
#else
                NR_FRAG_ACC bf;
                NR_LOAD_ACC_COL(bf, wgt_f32,
                                pc.b_off + uint(hh) * uint(NR_WIN * NR_WIN)
                                + (tok0 + uint(m) * 16u) * uint(NR_WIN) + uint(j) * 16u,
                                uint(NR_WIN));
#endif
#endif
                for (int c = 0; c < 8; c += 2)
                    pq2[j][c / 2] =
#if NR_BIAS_SEED
                        nr_swin_exp2(vec2(lg[j][c],lg[j][c+1]));
#elif NR_BAKED_EXP_BIAS
                        nr_swin_exp_baked(vec2(lg[j][c],lg[j][c+1]),vec2(bf[c],bf[c+1]));
#else
                        nr_swin_exp2(vec2(lg[j][c] + bf[c], lg[j][c + 1] + bf[c + 1]));
#endif
            }
            NR_F16 sum = nr_swin_probability_sum(pq2);
            float inv = float(NR_F16(1.0 / float(max(sum, NR_F16(NR_SUM_FLOOR)))));
            for (int j = 0; j < NR_JF; ++j) {
                NR_FRAG_ACC16 ptmp;
                for (int c = 0; c < 4; ++c) {
                    float x = float(pq2[j][c].x) * inv;
                    float y = float(pq2[j][c].y) * inv;
#if NR_PROB_BOUNDED && NR_PROB_PK == 2
                    fe4m3vec2 q = fe4m3vec2(vec2(pq2[j][c]) * inv);
#elif NR_PROB_BOUNDED && NR_PROB_PK
                    fe4m3vec2 q = fe4m3vec2(pq2[j][c] * f16vec2(NR_F16(inv)));
#elif NR_PROB_BOUNDED
                    fe4m3vec2 q = fe4m3vec2(NR_N2_P(x,y));
#else
                    fe4m3vec2 q = nr_quant_pair(NR_N2_P(x, y));
#endif
                    ptmp[2 * c] = q.x;
                    ptmp[2 * c + 1] = q.y;
                }
                NR_STAGE_ACC_TO_B_ROW(pb[m][j], NR_SCR_ARR, NR_SCR_OFF, ptmp);
            }
        }
        barrier(); // Retire lds_y Q/K/P wave-private scratch before Pass V writes V tiles
        {
            // ---- pass V: rows [hh*3*NR_DF + 2*NR_DF, +NR_DF) ----
            NR_ACCF acc[NR_MF][NR_DF];
            for (int m = 0; m < NR_MF; ++m)
                for (int d = 0; d < NR_DF; ++d) acc[m][d] = NR_ACCZERO;
            for (int k = 0; k < NR_CF; ++k) {
                NR_FRAG_B yk[NR_MF];
                for (int m = 0; m < NR_MF; ++m)
                    NR_LOAD_B(yk[m], lds_x, NR_LXB_
                              uint(m * NR_CF + k) * 256u + NR_OPQ(130u), 16u);
#if defined(NR_PACKED_QKV)
#if NR_ACC_F16 != 0 || NR_QK_TOGETHER != 1 || NR_DF != 2
#error "paired QKV weights require the FP32 Q/K-together head-split path"
#endif
                for(int r=0;r<NR_DF;r+=2) {
                    NR_OPA wf0,wf1;
                    NR_WEIGHT_PAIR_S(wf0,wf1,pc.qkv_off,uint(hh*3*NR_DF+2*NR_DF+r),uint(k),uint(NR_CF),16)
                    for(int m=0;m<NR_MF;++m) NR_MGA(m) NR_MMA(acc[m][r],wf0,yk[m]);
                    for(int m=0;m<NR_MF;++m) NR_MGA(m) NR_MMA(acc[m][r+1],wf1,yk[m]);
                }
#else
                for (int r = 0; r < NR_DF; ++r) {
                    NR_OPA wf;
                    NR_LOAD_WA(wf,
                              NR_TILE(pc.qkv_off,
                                      uint(hh * 3 * NR_DF + 2 * NR_DF + r) * 16u,
                                      uint(k) * 16u, uint(NR_C)), 16u);
                    for (int m = 0; m < NR_MF; ++m) NR_MMA(acc[m][r], wf, yk[m]);
                }
#endif
                if (NR_ACC_F16 > 0 && (k + 1) % NR_ACC_F16 == 0)
                    for (int m = 0; m < NR_MF; ++m)
                        for (int r = 0; r < NR_DF; ++r) NR_RND(acc[m][r])
                NR_KFENCE(16)
            }
            for (int m = 0; m < NR_MF; ++m) NR_MGK(m)
                for (int d = 0; d < NR_DF; ++d) {
                    NR_FRAG_E4M3 vf;
                    for (int c = 0; c < 8; c += 2) {
                        fe4m3vec2 qp = nr_quant_pair(NR_N2_V(
                            acc[m][d][c],
                            acc[m][d][c + 1]));
                        vf[c] = qp.x;
                        vf[c + 1] = qp.y;
                    }
                    NR_V_LDS_STORE(vf, lds_y, NR_LXB_
                                     uint(m * NR_CF + hh * NR_DF + d) * 256u, 16u);
                }
            subgroupBarrier();
        }
#else
        for (int m = 0; m < NR_MF; ++m) {
            NR_ACCF qkv[3 * NR_DF];
            for (int r = 0; r < 3 * NR_DF; ++r) qkv[r] = NR_ACCZERO;
#if NR_WPF
#define NR_WPF_Q_TOT (NR_CF * 3 * NR_DF)
#define NR_WPF_Q_ADDR(i) NR_TILE(pc.qkv_off,                                  \
                                 uint(hh * 3 * NR_DF + (i) % (3 * NR_DF)) * 16u, \
                                 uint((i) / (3 * NR_DF)) * 16u, uint(NR_C))
            NR_OPA wpq[NR_WPF_SLOTS];
            NR_WPF_PRIME(wpq, NR_WPF_Q_TOT, NR_WPF_Q_ADDR)
#endif
            NR_MGA(m)
            for (int k = 0; k < NR_CF; ++k) {
                for (int r = 0; r < 3 * NR_DF; ++r) {
#if NR_WPF
                    NR_WPF_STEP(wpq, k * 3 * NR_DF + r, NR_WPF_Q_TOT, NR_WPF_Q_ADDR)
#define NR_WPF_WF_Q NR_WPF_AT(wpq, k * 3 * NR_DF + r)
#else
#if NR_V_SWAP
#error "NR_V_SWAP requires RDNA4 FP8"
#endif
                    NR_OPA wf;
                    NR_C32_WEIGHT(wf,pc.qkv_off,uint(hh*3*NR_DF+r),uint(k),uint(NR_CF));
#define NR_WPF_WF_Q wf
#endif
                    NR_MMA(qkv[r], NR_WPF_WF_Q, NR_QKV_SRC(m, k));
                }
                if (NR_ACC_F16 > 0 && (k + 1) % NR_ACC_F16 == 0)
                    for (int r = 0; r < 3 * NR_DF; ++r) NR_RND(qkv[r])
            }
#if NR_PACKED_SWIN_MATH
#if NR_NORM_F32
            float sqp[4];
            for (int i=0;i<4;++i) { sqp[i]=0.0; }
            for (int c=0;c<8;++c)
                for (int d=0;d<NR_DF;++d) {
                    const float q = NR_QKVA(m, d)[c];
                    sqp[c&3] = fma(q, q, sqp[c&3]);
                }
            float skp[4];
            for (int i=0;i<4;++i) { skp[i]=0.0; }
            for (int c=0;c<8;++c)
                for (int d=0;d<NR_DF;++d) {
                    const float k = NR_QKVA(m, NR_DF + d)[c];
                    skp[c&3] = fma(k, k, skp[c&3]);
                }
#if NR_QK_SCALE_FAST == 3
            vec2 sqk[1];
            sqk[0] = vec2((sqp[0]+sqp[1])+(sqp[2]+sqp[3]),
                          (skp[0]+skp[1])+(skp[2]+skp[3]));
            sqk[0] += subgroupShuffleXor(sqk[0],16u);
#else
            f16vec2 sqk[1];
            sqk[0] = NR_N2_NORM((sqp[0]+sqp[1])+(sqp[2]+sqp[3]),
                                (skp[0]+skp[1])+(skp[2]+skp[3]));
            sqk[0] = sqk[0] + unpackFloat2x16(
                subgroupShuffleXor(packFloat2x16(sqk[0]), 16u));
#endif
#else
            f16vec2 sqk[8];
            for (int c=0;c<8;++c) {
                sqk[c]=f16vec2(0.0hf);
                for (int d=0;d<NR_DF;++d) {
                    f16vec2 qk=NR_N2_NSQ(NR_QKVA(m, d)[c],NR_QKVA(m, NR_DF+d)[c]);
                    f16vec2 square=qk*qk;
                    sqk[c]=sqk[c]+square;
                }
#if !NR_NORM_LATE_SHUFFLE
                uint other=subgroupShuffleXor(packFloat2x16(sqk[c]),16u);
                sqk[c]=sqk[c]+unpackFloat2x16(other);
#endif
            }
            for(int stride=4;stride>0;stride/=2)for(int c=0;c<stride;++c)
                sqk[c]=sqk[c]+sqk[c+stride];
#if NR_NORM_LATE_SHUFFLE
            {
                uint other=subgroupShuffleXor(packFloat2x16(sqk[0]),16u);
                sqk[0]=sqk[0]+unpackFloat2x16(other);
            }
#endif
#endif
#if NR_QK_SCALE_FAST == 3
            float nq=inversesqrt(max(sqk[0].x,0.000062));
            float nk=inversesqrt(max(sqk[0].y,0.000062));
#elif NR_ABLATE_NORM == 1
            NR_F16 nq=NR_F16(1.0), nk=NR_F16(1.0);
#elif NR_ABLATE_NORM == 2
            NR_F16 nq=hscale, nk=hscale;
#else
            NR_F16 nq=nr_norm_rsq(sqk[0].x);
            NR_F16 nk=nr_norm_rsq(sqk[0].y);
#endif
#else
            NR_F16 sq[8], sk[8];
            for(int c=0;c<8;++c) {
                sq[c]=NR_F16(0.0);sk[c]=NR_F16(0.0);
                for(int d=0;d<NR_DF;++d) {
                    NR_F16 q=NR_F16(NR_QKVA(m, d)[c]),k=NR_F16(NR_QKVA(m, NR_DF+d)[c]);
                    sq[c]=NR_F16(sq[c]+NR_F16(q*q));sk[c]=NR_F16(sk[c]+NR_F16(k*k));
                }
                sq[c]=NR_F16(sq[c]+NR_F16(subgroupShuffleXor(float(sq[c]),16u)));
                sk[c]=NR_F16(sk[c]+NR_F16(subgroupShuffleXor(float(sk[c]),16u)));
            }
            for(int stride=4;stride>0;stride/=2)for(int c=0;c<stride;++c) {
                sq[c]=NR_F16(sq[c]+sq[c+stride]);sk[c]=NR_F16(sk[c]+sk[c+stride]);
            }
            NR_F16 nq=nr_norm_rsq(sq[0]);
            NR_F16 nk=nr_norm_rsq(sk[0]);
#endif
            const uint t0 = tok0 + uint(m) * 16u;
            for (int d = 0; d < NR_DF; ++d) {
                NR_FRAG_ACC16 qtmp;
#if NR_QBATCH_ON
#define NR_QV_Q(c) (((NR_N2_Q(NR_QKVA(m, d)[c], NR_QKVA(m, d)[(c) + 1]))      \
                     * f16vec2(nq)) * f16vec2(hscale))
                NR_QRUN8(qtmp, NR_QV_Q)
#undef NR_QV_Q
#elif NR_QUANT_PAIRED
                for (int c = 0; c < 8; c += 2) {
#if NR_QK_SCALE_FAST
                    NR_QK_QT qp = nr_qscale_fast(vec2(NR_QKVA(m,d)[c],NR_QKVA(m,d)[c+1]),nq,hscale);
#else
                    f16vec2 qv = NR_N2_Q(NR_QKVA(m, d)[c], NR_QKVA(m, d)[c + 1]);
                    qv = (qv * f16vec2(nq)) * f16vec2(hscale);
                    NR_QK_QT qp = NR_QP_Q(qv);
#endif
                    qtmp[c] = qp.x;
                    qtmp[c + 1] = qp.y;
                }
#else
                for (int c = 0; c < 8; ++c)
                    qtmp[c] = nr_quant_e4m3(NR_F16(NR_F16(NR_F16(NR_QKVA(m, d)[c]) * nq) * hscale));
#endif
                NR_STAGE_ACC_TO_B_ROW(qb[m][d], wave_lds[wave], 0u, qtmp);

                NR_QK_STAGE_FRAG kf;
#if NR_QBATCH_ON
#define NR_QV_K(c) (NR_N2_K(NR_QKVA(m, NR_DF + d)[c],                         \
                            NR_QKVA(m, NR_DF + d)[(c) + 1]) * f16vec2(nk))
                NR_QRUN8(kf, NR_QV_K)
#undef NR_QV_K
#elif NR_QUANT_PAIRED
                for (int c = 0; c < 8; c += 2) {
#if NR_QK_SCALE_FAST
                    NR_QK_QT qp = nr_kscale_fast(vec2(NR_QKVA(m,NR_DF+d)[c],NR_QKVA(m,NR_DF+d)[c+1]),nk);
#else
                    f16vec2 kv = NR_N2_K(NR_QKVA(m, NR_DF + d)[c],
                                         NR_QKVA(m, NR_DF + d)[c + 1]);
                    NR_QK_QT qp = NR_QP_K(kv * f16vec2(nk));
#endif
                    kf[c] = qp.x;
                    kf[c + 1] = qp.y;
                }
#else
                for (int c = 0; c < 8; ++c)
                    kf[c] = nr_quant_e4m3(NR_F16(NR_F16(NR_QKVA(m, NR_DF + d)[c]) * nk));
#endif
#if NR_K_REGS
                NR_STORE_ACC_COL(kf, wave_lds[wave], 0u, 16u);
                subgroupBarrier();
                NR_LOAD_A(kreg[m][d], wave_lds[wave], 0u, 16u);
                subgroupBarrier();
#else
                NR_STORE_ACC_COL(kf, lds_k, t0 * uint(NR_HD) + uint(d) * 16u, uint(NR_HD));
#endif
                NR_PV_STAGE_FRAG vf;
#if NR_QBATCH_ON
#define NR_QV_V(c) NR_N2_V(NR_QKVA(m, 2 * NR_DF + d)[c],                      \
                           NR_QKVA(m, 2 * NR_DF + d)[(c) + 1])
                NR_QRUN8(vf, NR_QV_V)
#undef NR_QV_V
#elif NR_QUANT_PAIRED
                for (int c = 0; c < 8; c += 2) {
                    NR_PV_QT qp = NR_QP_V(NR_N2_V(
                        NR_QKVA(m, 2 * NR_DF + d)[c],
                        NR_QKVA(m, 2 * NR_DF + d)[c + 1]));
                    vf[c] = qp.x;
                    vf[c + 1] = qp.y;
                }
#else
                for (int c = 0; c < 8; ++c)
                    vf[c] = nr_quant_e4m3(NR_F16(NR_QKVA(m, 2 * NR_DF + d)[c]));
#endif
#if NR_V_REGS
                NR_STORE_ACC(vf, wave_lds[wave], 0u, 16u);
                subgroupBarrier();
                NR_LOAD_A(vreg[d][m], wave_lds[wave], 0u, 16u);
                subgroupBarrier();
#else
                NR_STORE_ACC(vf, lds_v, NR_V_LDS_OFFSET + uint(d) * 16u * uint(NR_WIN) + t0, uint(NR_WIN));
#endif
            }
        }
        barrier();
        NR_PROF_STAGE_LAST(4)
        NR_PV_OPB pb[NR_MF][NR_JF];
#if NR_QUANT_PAIRED
        f16vec2 pq2[NR_MF][NR_JF][4];
#else
        float pq[NR_MF][NR_JF][8];
#endif
        for (int j = 0; j < NR_JF; ++j) {
            NR_ACCF lg[NR_MF];
#if NR_BIAS_SEED
            for (int m = 0; m < NR_MF; ++m) lg[m] = nr_swin_bias_seed(uint(hh),uint(m),uint(j),tok0);
#else
            for (int m = 0; m < NR_MF; ++m) lg[m] = NR_ACCZERO;
#endif
            for (int d = 0; d < NR_DF; ++d) {
#if NR_K_REGS
                NR_QK_OPA kf = kreg[j][d];
#else
                NR_QK_OPA kf;
                NR_LOAD_A(kf, lds_k, uint(j) * 16u * uint(NR_HD) + uint(d) * 16u,
                          uint(NR_HD));
#endif
                for (int m = 0; m < NR_MF; ++m) NR_MGA(m) NR_MMA(lg[m], kf, qb[m][d]);
            }
            for (int m = 0; m < NR_MF; ++m) NR_MGA(m) {
#if !NR_BIAS_SEED
#if NR_SWIN_BIAS_F16
                NR_FRAG_ACC16 bhalf;
                NR_LOAD_ACC_COL(bhalf, wgt_f16,
                                pc.b_off + uint(hh) * uint(NR_WIN * NR_WIN)
                                + (tok0 + uint(m) * 16u) * uint(NR_WIN) + uint(j) * 16u,
                                uint(NR_WIN));
#if NR_ABLATE_BIAS
                NR_ACCF bf = NR_ACCZERO;
#elif NR_F16_MMA
                NR_ACCF bf = bhalf;
#else
                NR_FRAG_ACC bf = NR_FRAG_ACC(bhalf);
#endif
#elif NR_F16_MMA
                NR_FRAG_ACC bwide;
                NR_LOAD_ACC_COL(bwide, wgt_f32,
                                pc.b_off + uint(hh) * uint(NR_WIN * NR_WIN)
                                + (tok0 + uint(m) * 16u) * uint(NR_WIN) + uint(j) * 16u,
                                uint(NR_WIN));
                NR_ACCF bf = NR_ACCF(bwide);
#else
                NR_FRAG_ACC bf;
                NR_LOAD_ACC_COL(bf, wgt_f32,
                                pc.b_off + uint(hh) * uint(NR_WIN * NR_WIN)
                                + (tok0 + uint(m) * 16u) * uint(NR_WIN) + uint(j) * 16u,
                                uint(NR_WIN));
#endif
#endif
#if NR_PACKED_SWIN_MATH
                for (int c = 0; c < 8; c += 2) {
#if NR_BIAS_SEED
                    f16vec2 e = nr_swin_exp2(vec2(lg[m][c],lg[m][c+1]));
#elif NR_BAKED_EXP_BIAS
                    f16vec2 e = nr_swin_exp_baked(vec2(lg[m][c],lg[m][c+1]),vec2(bf[c],bf[c+1]));
#else
                    f16vec2 e = nr_swin_exp2(vec2(lg[m][c] + bf[c], lg[m][c+1] + bf[c+1]));
#endif
#if NR_QUANT_PAIRED
                    pq2[m][j][c/2] = e;
#else
                    pq[m][j][c] = float(e.x);
                    pq[m][j][c+1] = float(e.y);
#endif
                }
#else
#if NR_QUANT_PAIRED
                for (int c = 0; c < 8; c += 2)
                    pq2[m][j][c/2] = f16vec2(nr_fast_exp(lg[m][c]+bf[c]),nr_fast_exp(lg[m][c+1]+bf[c+1]));
#else
                for (int c = 0; c < 8; ++c)
                    pq[m][j][c] = nr_fast_exp(lg[m][c] + bf[c]);
#endif
#endif
            }
        }
        for (int m = 0; m < NR_MF; ++m) NR_MGA(m) {
#if NR_QUANT_PAIRED
            NR_F16 sum=nr_swin_probability_sum(pq2[m]);
            float inv=float(NR_F16(1.0/float(max(sum,NR_F16(NR_SUM_FLOOR)))));
            for (int j=0;j<NR_JF;++j) {
                NR_FRAG_ACC16 ptmp;
                for (int c=0;c<4;++c) {
#if NR_ATT_F16_PV
                    NR_PV_QT q = pq2[m][j][c] * f16vec2(NR_F16(inv));
#else
                    float x=float(pq2[m][j][c].x)*inv;
                    float y=float(pq2[m][j][c].y)*inv;
#if NR_PROB_BOUNDED && NR_PROB_PK == 2
                    NR_PV_QT q=fe4m3vec2(vec2(pq2[m][j][c]) * inv);
#elif NR_PROB_BOUNDED && NR_PROB_PK
                    NR_PV_QT q=fe4m3vec2(pq2[m][j][c] * f16vec2(NR_F16(inv)));
#elif NR_PROB_BOUNDED
                    NR_PV_QT q=fe4m3vec2(NR_N2_P(x,y));
#else
                    NR_PV_QT q=NR_QP_P(NR_N2_P(x,y));
#endif
#endif
                    ptmp[2*c]=q.x;
                    ptmp[2*c+1]=q.y;
                }
                NR_STAGE_ACC_TO_B_ROW(pb[m][j], wave_lds[wave], 0u, ptmp);
            }
#else
            NR_F16 part[8];
            for (int c = 0; c < 8; ++c) {
                part[c] = NR_F16(0.0);
                for (int j = 0; j < NR_JF; ++j) {
                    NR_F16 pair = NR_F16(pq[m][j][c]
                        + subgroupShuffleXor(pq[m][j][c], 16u));
                    part[c] = NR_F16(part[c] + pair);
                }
            }
            NR_F16 even = NR_F16(NR_F16(NR_F16(part[0]+part[2])+part[4])+part[6]);
            NR_F16 odd = NR_F16(NR_F16(NR_F16(part[1]+part[3])+part[5])+part[7]);
            NR_F16 sum = NR_F16(even + odd);
            const float inv = float(NR_F16(1.0 / float(max(sum, NR_F16(NR_SUM_FLOOR)))));
            for (int j = 0; j < NR_JF; ++j) {
                NR_FRAG_ACC16 ptmp;
#if NR_QBATCH_ON
#define NR_QV_PB(c) f16vec2(NR_F16(pq[m][j][c] * inv),                        \
                            NR_F16(pq[m][j][(c) + 1] * inv))
                NR_QRUN8(ptmp, NR_QV_PB)
#undef NR_QV_PB
#else
                for (int c = 0; c < 8; ++c)
                    ptmp[c] = nr_quant_e4m3(NR_F16(pq[m][j][c] * inv));
#endif
                NR_STAGE_ACC_TO_B_ROW(pb[m][j], wave_lds[wave], 0u, ptmp);
            }
#endif
        }
#endif
        NR_PROF_STAGE_LAST(5)
        for (int e = 0; e < NR_DF; ++e) {
            NR_ACCF a[NR_MF];
            for (int m = 0; m < NR_MF; ++m) a[m] = NR_ACCZERO;
            for (int j = 0; j < NR_JF; ++j) NR_MGJ(j) {
                NR_PV_OPA vf;
#if NR_V_REGS
                vf = vreg[e][j];
#elif NR_HWAVES
                NR_V_LDS_LOAD(vf, lds_y, NR_LXB_
                              uint(j * NR_CF + hh * NR_DF + e) * 256u
                              + NR_OPQ(192u), 16u);
#else
                NR_LOAD_A(vf, lds_v, NR_V_LDS_OFFSET + uint(e) * 16u * uint(NR_WIN) + uint(j) * 16u,
                          uint(NR_WIN));
#endif
                for (int m = 0; m < NR_MF; ++m) NR_MGA(m) NR_MMA(a[m], vf, pb[m][j]);
                if (NR_ACC_F16 > 0 && (j + 1) % NR_ACC_F16 == 0)
                    for (int m = 0; m < NR_MF; ++m) NR_RND(a[m])
            }
            for (int m = 0; m < NR_MF; ++m) NR_MGA(m) {
                NR_STAGE_FRAG out_context;
#if NR_QBATCH_ON
#define NR_QV_CTX(c) NR_N2_CTX(a[m][c], a[m][(c) + 1])
                NR_QRUN8(out_context, NR_QV_CTX)
#undef NR_QV_CTX
#elif NR_QUANT_PAIRED
                for (int c = 0; c < 8; c += 2) {
                    NR_QPAIR_T qp = NR_QP_CTX(NR_N2_CTX(a[m][c], a[m][c + 1]));
                    out_context[c] = qp.x;
                    out_context[c + 1] = qp.y;
                }
#else
                for (int c = 0; c < 8; ++c)
                    out_context[c] = nr_quant_e4m3(NR_F16(a[m][c]));
#endif
#if NR_HWAVES
                NR_STORE_ACC_COL(out_context, lds_y, NR_LXB_
                                 uint(m * NR_CF + hh * NR_DF + e) * 256u, 16u);
#elif NR_CONTEXT_LDS
                NR_STORE_ACC_COL(out_context, lds_context,
                    (tok0+uint(m)*16u)*uint(NR_C)+uint(hh*NR_DF+e)*16u, uint(NR_C));
#else
                NR_STAGE_ACC_TO_B_ROW(cq[m][hh * NR_DF + e], wave_lds[wave], 0u, out_context);
#endif
            }
        }
#if NR_HEADS > 1
        barrier();
#endif
    }

#if NR_CONTEXT_LDS
    // Reload constant-index FP8 fragments after the final head barrier.
    for (int m=0;m<NR_MF;++m) for (int k=0;k<NR_CF;++k)
        NR_LOAD_B(cq[m][k], lds_context,
                  (tok0+uint(m)*16u)*uint(NR_C)+uint(k)*16u, uint(NR_C));
#endif
    // ---- stage 6: the output projection and the attention skip ------------
    NR_PROF_STAGE(6)
#if NR_IMGOUT_REGS
    // One RGB triple per token *pair* of fragments, summed across the n loop in
    // the original's channel order. `nr_io_lo` picks which of the pair a lane
    // owns; the token it lands on is `tok0 + 2p*16 + lane` for both halves.
    const bool nr_io_lo = lane < 16u;
    const uint nr_io_wp = NR_IMG_WOFF >> 1u;
    vec3 nr_io_o[NR_MF / 2];
    for (int p = 0; p < NR_MF / 2; ++p) nr_io_o[p] = vec3(0.0);
#ifdef NR_TEMPORAL_HISTORY
    float nr_io_ow[NR_MF / 2];
    for (int p = 0; p < NR_MF / 2; ++p) nr_io_ow[p] = 0.0;
#endif
// Two channels a step, exactly `image_w_off`'s uint pairing, so the weights and
// the summation sequence are the ones the LDS form used.
#ifdef NR_TEMPORAL_HISTORY
#if NR_IO_DOT2
#define NR_IO_W3(p_, ci_) { \
        const f16vec2 ww=unpackFloat2x16(wgt_u32[nr_io_wp+48u+(ci_)]); \
        nr_io_ow[p_]=nr_fdot2mix(av, ww, nr_io_ow[p_]); }
#else
#define NR_IO_W3(p_, ci_) { \
        const f16vec2 ww=unpackFloat2x16(wgt_u32[nr_io_wp+48u+(ci_)]); \
        nr_io_ow[p_]+=nr_io_a*float(ww.x); nr_io_ow[p_]+=nr_io_a1*float(ww.y); }
#endif
#else
#define NR_IO_W3(p_, ci_) {}
#endif
// The pair travels as a packed uint - two f16 in one VGPR, which is how the
// accumulator already holds them - so the select and the cross-lane exchange
// are one instruction for two channels, and the multiply still reads
// `float(f16) * float(f16)` exactly as the LDS form did. That shape matters:
// widening the activation before the select breaks the f16-source pattern ACO
// contracts, and the picture moves by one code on 0.4% of channel samples.
#if NR_IO_DOT2
#define NR_IO_ACC(p_, ci_, u_) { \
        const f16vec2 av=unpackFloat2x16(u_); \
        const f16vec2 wx=unpackFloat2x16(wgt_u32[nr_io_wp+(ci_)]); \
        const f16vec2 wy=unpackFloat2x16(wgt_u32[nr_io_wp+16u+(ci_)]); \
        const f16vec2 wz=unpackFloat2x16(wgt_u32[nr_io_wp+32u+(ci_)]); \
        nr_io_o[p_].x=nr_fdot2mix(av, wx, nr_io_o[p_].x); \
        nr_io_o[p_].y=nr_fdot2mix(av, wy, nr_io_o[p_].y); \
        nr_io_o[p_].z=nr_fdot2mix(av, wz, nr_io_o[p_].z); \
        NR_IO_W3(p_, ci_) }
#else
#define NR_IO_ACC(p_, ci_, u_) { \
        const f16vec2 av=unpackFloat2x16(u_); \
        const float nr_io_a=float(av.x), nr_io_a1=float(av.y); \
        const f16vec2 wx=unpackFloat2x16(wgt_u32[nr_io_wp+(ci_)]); \
        const f16vec2 wy=unpackFloat2x16(wgt_u32[nr_io_wp+16u+(ci_)]); \
        const f16vec2 wz=unpackFloat2x16(wgt_u32[nr_io_wp+32u+(ci_)]); \
        nr_io_o[p_].x+=nr_io_a*float(wx.x); nr_io_o[p_].x+=nr_io_a1*float(wx.y); \
        nr_io_o[p_].y+=nr_io_a*float(wy.x); nr_io_o[p_].y+=nr_io_a1*float(wy.y); \
        nr_io_o[p_].z+=nr_io_a*float(wz.x); nr_io_o[p_].z+=nr_io_a1*float(wz.y); \
        NR_IO_W3(p_, ci_) }
#endif
#endif
#if NR_WPF
    // Flat over (n, k): NR_CF * NR_CF weight tiles of the output projection.
#define NR_WPF_OP_TOT (NR_CF * NR_CF)
#define NR_WPF_OP_ADDR(i) NR_TILE(pc.op_off, uint((i) / NR_CF) * 16u,         \
                                  uint((i) % NR_CF) * 16u, uint(NR_C))
    NR_OPA wpop[NR_WPF_SLOTS];
    NR_WPF_PRIME(wpop, NR_WPF_OP_TOT, NR_WPF_OP_ADDR)
#endif
#if (NR_PACKED_DENSE & 4) && NR_HWAVES
#error "packed dense weights require the FP8 RDNA4 path"
#endif
#if NR_HWAVES
    for (int nn = 0; nn < NR_DF; ++nn) {
        const int n = nrhw_h * NR_DF + nn;
        NR_FRAG_ACC16 y_acc[NR_MF];
        for (int m = 0; m < NR_MF; ++m)
            NR_LOAD_ACC_COL(y_acc[m], lds_x, NR_LXB_
                            uint(m * NR_CF + n) * 256u + NR_OPQ(80u), 16u);
        subgroupBarrier();
        const uint st6_scr = NR_LXB_ uint(NR_CF + n) * 256u;
        for (uint nr_i = lane; nr_i < 256u; nr_i += 32u)
            lds_x[st6_scr + nr_i] = NR_F16(wgt_f32[pc.ars_off + uint(n) * 16u + (nr_i >> 4u)]);
        subgroupBarrier();
        NR_FRAG_ACC16 ars_acc;
        NR_LOAD_ACC(ars_acc, lds_x, st6_scr, 16u);
        subgroupBarrier();
#else
    for (int n = 0; n < NR_CF; ++n) {
        for (uint nr_i = lane; nr_i < 256u; nr_i += 32u)
            wave_lds[wave][nr_i] = NR_F16(wgt_f32[pc.ars_off + uint(n) * 16u + (nr_i >> 4u)]);
        subgroupBarrier();
        NR_FRAG_ACC16 ars_acc;
        NR_LOAD_ACC(ars_acc, wave_lds[wave], 0u, 16u);
        subgroupBarrier();
#endif
        NR_ACCF a[NR_MF];
        for (int m = 0; m < NR_MF; ++m) a[m] = NR_ACCZERO;
#if NR_PTX_ACC
        for (int m = 0; m < NR_MF; ++m) for (int c = 0; c < 8; ++c) {
#if NR_ABLATE_RESID
            const NR_F16 residual = NR_F16(0.0);
#else
            const NR_F16 residual = NR_F16(NR_F16(NR_Y(m, n, c)) * ars_acc[c]);
#endif
#if NR_F16_MMA
            a[m][c] = residual;
#else
            a[m][c] = float(residual);
#endif
        }
#endif
        for (int k = 0; k < NR_CF; ++k) {
#if NR_HWAVES
            NR_FRAG_B cqk[NR_MF];
            for (int m = 0; m < NR_MF; ++m)
                NR_LOAD_B(cqk[m], lds_y, NR_LXB_
                          uint(m * NR_CF + k) * 256u + NR_OPQ(64u + uint(nn)), 16u);
#define NR_CQ(m, k) cqk[m]
#else
#define NR_CQ(m, k) cq[m][k]
#endif
#if NR_WPF
            NR_WPF_STEP(wpop, n * NR_CF + k, NR_WPF_OP_TOT, NR_WPF_OP_ADDR)
#define NR_WPF_WF_OP NR_WPF_AT(wpop, n * NR_CF + k)
#else
            NR_OPA wf;
            NR_C32_WEIGHT(wf,pc.op_off,uint(n),uint(k),uint(NR_CF));
#define NR_WPF_WF_OP wf
#endif
            for (int m = 0; m < NR_MF; ++m) NR_MGA(m) NR_MMA(a[m], NR_WPF_WF_OP, NR_CQ(m, k));
            if (NR_ACC_F16 > 0 && (k + 1) % NR_ACC_F16 == 0)
                for (int m = 0; m < NR_MF; ++m) NR_RND(a[m])
        }
        for (int m = 0; m < NR_MF; ++m) NR_MGA(m) {
#ifdef NR_FINAL_F16
            NR_FRAG_ACC16 of;
            for (int c = 0; c < 8; ++c)
                of[c] = NR_F16(a[m][c]
#if !NR_PTX_ACC
                    + float(ars_acc[c]) * NR_Y(m, n, c)
#endif
                    );
#ifdef NR_FUSED_IMAGE_OUTPUT
#if NR_IMGOUT_REGS
#error "NR_IMGOUT_REGS not supported on rdna3"
#else
            NR_STORE_ACC_COL(of,image_features,(tok0+uint(m)*16u)*32u+uint(n)*16u,32u);
#endif
#else
            if (!nr_tile_oob((tok0 + uint(m) * 16u) / 16u))
                NR_STORE_ACC_COL(of, act_f16,
                    pc.o_off + nr_tile_base((tok0 + uint(m) * 16u) / 16u)
                    + uint(n) * 256u, 16u);
#endif
#else
            NR_FRAG_E4M3 of;
            NR_F16 wide[8];
#if NR_Q32_STAGE
            float widef[8];
#endif
#if NR_Q32_STAGE && NR_Q32_POOL
#define NR_WIDE_F(c) widef[c]
#else
#define NR_WIDE_F(c) float(wide[c])
#endif
            for (int c = 0; c < 8; ++c) {
#if NR_Q32_STAGE
                widef[c] = a[m][c]
#if !NR_PTX_ACC
                    + float(ars_acc[c]) * NR_Y(m, n, c)
#endif
                    ;
                wide[c] = NR_F16(widef[c]);
#else
                wide[c] = NR_F16(a[m][c]
#if !NR_PTX_ACC
                    + float(ars_acc[c]) * NR_Y(m, n, c)
#endif
                    );
#endif
                of[c] = nr_quant_e4m3(wide[c]);
            }

#ifdef NR_POOL_F16
#if NR_PERSIST_DS
            [[dont_flatten]] if (nr_ds_layer) {
#endif
            const uint q = (tok0 + uint(m) * 16u) / 16u;
            const int tx = 2 * int(nr_wx) + pc.shift + int(q & 1u);
            const int ty = 2 * int(nr_wy) + pc.shift_y + int(q >> 1u);
            NR_FRAG_ACC16 pool_in;
            for (int c = 0; c < 8; ++c) pool_in[c] = NR_F16(NR_WIDE_F(c));
#if NR_HWAVES
            NR_STORE_ACC_COL(pool_in, lds_x, st6_scr, 16u);
#else
            NR_STORE_ACC_COL(pool_in, wave_lds[wave], 0u, 16u);
#endif
            subgroupBarrier();
            for (uint nr_i = lane; nr_i < 64u; nr_i += 32u) {
                const uint blk = nr_i >> 4u;
                const uint ch_in = nr_i & 15u;
                const uint bx = blk & 1u;
                const uint by = blk >> 1u;
                const uint s00 = (by * 2u) * 4u + (bx * 2u);
#if NR_HWAVES
                const float v00 = float(lds_x[st6_scr + s00 * 16u + ch_in]);
                const float v01 = float(lds_x[st6_scr + (s00 + 1u) * 16u + ch_in]);
                const float v10 = float(lds_x[st6_scr + (s00 + 4u) * 16u + ch_in]);
                const float v11 = float(lds_x[st6_scr + (s00 + 5u) * 16u + ch_in]);
#else
                const float v00 = float(wave_lds[wave][s00 * 16u + ch_in]);
                const float v01 = float(wave_lds[wave][(s00 + 1u) * 16u + ch_in]);
                const float v10 = float(wave_lds[wave][(s00 + 4u) * 16u + ch_in]);
                const float v11 = float(wave_lds[wave][(s00 + 5u) * 16u + ch_in]);
#endif
                const NR_F16 p0 = NR_F16(v00 + v01);
                const NR_F16 p1 = NR_F16(v10 + v11);
                const NR_F16 sum = NR_F16(float(p0) + float(p1));
                const NR_F16 mean = NR_F16(sum * NR_F16(0.25));
#ifdef NR_DS_PROJECT
                const uint lp = uint(2 * int(q >> 1u) + int(by)) * 4u
                              + uint(2 * int(q & 1u) + int(bx));
#if NR_HWAVES
                lds_x[NR_LXB_ uint(n) * 256u + lp * 16u + ch_in] = nr_quant_e4m3(mean);
#else
                lds_v[lp * uint(NR_C) + uint(n) * 16u + ch_in] = nr_quant_e4m3(mean);
#endif
#else
                const int px = tx * 2 + int(bx);
                const int py = ty * 2 + int(by);
                if (px >= 0 && py >= 0 &&
                    px < int(pc.pool_tiles_x * 4u) && py < int(pc.pool_tiles_y * 4u)) {
                    const uint tile = uint(py / 4) * pc.pool_tiles_x + uint(px / 4);
                    const uint slot = uint(py % 4) * 4u + uint(px % 4);
                    act_e4m3[pc.pool_off + (tile * uint(NR_CF) + uint(n)) * 256u + slot * 16u + ch_in]
                        = nr_quant_e4m3(mean);
                }
#endif
            }
            subgroupBarrier();
#if NR_PERSIST_DS
            }
#endif
#endif
#if NR_IMAGE
            if (!nr_tile_oob((tok0 + uint(m) * 16u) / 16u))
            NR_STORE_ACT_COL(of,
                             pc.o_off + nr_tile_base((tok0 + uint(m) * 16u) / 16u)
                             + uint(n) * 256u, 16u);
#else
            NR_STORE_ACT_COL(of, pc.o_off + wbase
                             + (tok0 + uint(m) * 16u) * uint(NR_C) + uint(n) * 16u,
                             uint(NR_C));
#endif
#endif
        }
    }
#ifdef NR_DS_PROJECT
#if NR_PERSIST_DS
    [[dont_flatten]] if (nr_ds_layer) {
#endif
    barrier();
    {
#if !NR_HWAVES
        NR_FRAG_B dsb[NR_CF];
        for (int kf = 0; kf < NR_CF; ++kf)
            NR_LOAD_B(dsb[kf], lds_v, uint(kf) * 16u, uint(NR_C));
#endif
        const int px0 = (2*int(nr_wx)+pc.shift)*2, py0 = (2*int(nr_wy)+pc.shift_y)*2;
        const uint writer_rows = pc.ds_writer_rows == 0u ? pc.ds_rows : pc.ds_writer_rows;
#if NR_DS_IDENTITY_FAST
        const bool ds_identity = pc.ds_mode != 2u && pc.ds_raster == pc.ds_crow && writer_rows == pc.ds_rows;
#endif
#if NR_HWAVES
        for (int ol = 0; ol < 2 * NR_DF; ++ol) {
            const int of = nrhw_h * 2 * NR_DF + ol;
#else
        for (int of = 0; of < 2 * NR_CF; ++of) {
#endif
            NR_ACCF acc = NR_ACCZERO;
            for (int kf = 0; kf < NR_CF; ++kf) {
                NR_OPA wf;
                NR_LOAD_WA(wf, pc.ds_w_off + uint(of * NR_CF + kf) * 256u, 16u);
#if NR_HWAVES
                NR_FRAG_B dsbk;
                NR_LOAD_B(dsbk, lds_x, NR_LXB_ uint(kf) * 256u + NR_OPQ(96u), 16u);
                NR_MMA(acc, wf, dsbk);
#else
                NR_MMA(acc, wf, dsb[kf]);
#endif
            }
            NR_FRAG_ACC16 out_f16 = NR_NARROW_ACC(acc);
            NR_STORE_ACC_COL(out_f16, NR_SCR_ARR, NR_SCR_OFF, 16u);
            subgroupBarrier();
            const uint sg = uint(of);
            for (uint nr_i = lane; nr_i < 256u; nr_i += 32u) {
                const uint pix = nr_i >> 4u;
                const uint col_c = nr_i & 15u;
                const int spx_i = px0 + int(pix & 3u);
                const int spy_i = py0 + int(pix >> 2u);
                const bool in_grid = spx_i >= 0 && spy_i >= 0 &&
                    spx_i < int(pc.pool_tiles_x * 4u) && spy_i < int(pc.pool_tiles_y * 4u);
                const uint spx = uint(max(spx_i, 0));
                const uint spy = uint(max(spy_i, 0));
#if NR_DS_IDENTITY_FAST
                uint dst_group, sdx, sdy;
                if (ds_identity) {
                    dst_group = sg; sdx = spx; sdy = spy;
                } else {
                    const uint linear = pc.ds_mode == 2u ? (sg * pc.ds_rows + spy) * pc.ds_crow + spx
                        : (sg * writer_rows + spy) * pc.ds_raster + spx;
                    dst_group = linear / (pc.ds_crow * pc.ds_rows);
                    const uint pixel = linear % (pc.ds_crow * pc.ds_rows);
                    sdx = pixel % pc.ds_crow; sdy = pixel / pc.ds_crow;
                }
#else
                const uint linear = pc.ds_mode == 2u ? (sg * pc.ds_rows + spy) * pc.ds_crow + spx
                    : (sg * writer_rows + spy) * pc.ds_raster + spx;
                const uint dst_group = linear / (pc.ds_crow * pc.ds_rows);
                const uint pixel = linear % (pc.ds_crow * pc.ds_rows);
                const uint sdx = pixel % pc.ds_crow, sdy = pixel / pc.ds_crow;
#endif
                const bool s_oob = (pc.ds_mode != 2u && (spy >= writer_rows || spx >= pc.ds_raster)) ||
                    sdx >= pc.ds_otx * 4u || dst_group >= pc.ds_n / 16u;
                NR_F16 outv = NR_SCR_ARR[NR_SCR_OFF + nr_i];
                if (pc.ds_writer_rows != 0u && (sdy >= pc.ds_writer_rows || sdx >= pc.ds_raster))
                    outv = NR_F16(0.0);
                if (pc.ds_clear_x != 0u && (sdx >= pc.ds_clear_x || sdy >= pc.ds_clear_y))
                    outv = NR_F16(0.0);
                const uint ob = pc.ds_o_off
                              + (((sdy / 4u) * pc.ds_otx + sdx / 4u) * (pc.ds_n / 16u) + dst_group) * 256u
                              + (4u * (sdy % 4u) + sdx % 4u) * 16u + col_c;
                if (in_grid && !s_oob)
                    act_e4m3[ob] = nr_quant_e4m3(outv);
            }
            subgroupBarrier();
        }
    }
#if NR_PERSIST_DS
    }
#endif
#endif
