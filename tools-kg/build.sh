#!/usr/bin/env bash
# kgnr.dll: this project's network for larp, from this tree. MINGW: the folder of x86_64-w64-mingw32-g++;
# VULKAN_HEADERS: the include folder. Output: build-kg/kgnr.dll and build-kg/kgnr_test.exe.
set -euo pipefail
cd -- "$(dirname -- "$0")/.."
out=build-kg; mkdir -p $out/obj
export PATH="$MINGW:$PATH"
source windows/build/arch/rdna4.sh
common=(-std=c++17 -O2 -DNDEBUG -DNR_INT4=1 -DNR_BUILD_STAMP="\"0.1.1-kg\"" -I"$VULKAN_HEADERS" -Iwindows/src -Iwindows/src/core
        -Iwindows/src/pe -I$out -Itools-kg/minhook/include)
python windows/build/generate_device_chain.py "$(dirname "$VULKAN_HEADERS")" $out/nr_device_chain_sizes.hpp > /dev/null
units=(core/nr_runtime core/nr_native_plan core/nr_renodx core/nr_frame_reuse core/nr_wilsjo2 pe/nr_pe_log pe/nr_pe_crash
       pe/nr_pe_interop pe/nr_vram_ledger pe/nr_pe_session pe/nr_pe_bridge pe/nr_pe_d3d12split pe/nr_pe_config
       pe/nr_dlssnr_model pe/nr_screenshot pe/nr_pe_renodx_route pe/nr_pe_vkdevice pe/nr_pe_control pe/nr_d3d12_passthrough
       pe/nr_d3d12_passthrough_backend pe/nr_d3d12_passthrough_net pe/nr_renodx_d3d12 pe/nr_frame_reuse_d3d12
       pe/nr_asi_wilsjo2 pe/nr_asi_wilsjo2_vk)
pids=()
one() { x86_64-w64-mingw32-g++ "$@"; }
for u in "${units[@]}"; do
    o=$out/obj/$(basename $u).o
    [[ $o -nt windows/src/$u.cpp ]] && continue
    d=("${common[@]}"); [[ $u == core/nr_runtime ]] && d+=("${NR_PRODUCT_DEFINES[@]}")
    one "${d[@]}" -c windows/src/$u.cpp -o $o 2> $o.log & pids+=("$!:$u")
done
for t in kgnr direct_state_host; do one "${common[@]}" -c tools-kg/$t.cpp -o $out/obj/$t.o 2> $out/obj/$t.log & pids+=("$!:$t"); done
for u in hook buffer trampoline hde/hde64; do
    o=$out/obj/mh_$(basename $u).o; [[ -f $o ]] || { x86_64-w64-mingw32-gcc -O2 -Itools-kg/minhook/include -Itools-kg/minhook/src -c tools-kg/minhook/src/$u.c -o $o & pids+=("$!:mh"); }
done
bad=0
for p in "${pids[@]}"; do wait ${p%%:*} || { bad=1; echo "== ${p#*:}"; grep -E 'error' $out/obj/$(basename ${p#*:})*.log | head -6; }; done
(( bad )) && exit 1
objs=($out/obj/mh_*.o); for u in "${units[@]}" kgnr direct_state_host; do objs+=($out/obj/$(basename $u).o); done
libs=(-ld3d12 -ld3d11 -ldxgi -lole32 -luuid -lversion -lwindowscodecs -static -static-libgcc -static-libstdc++)
bash windows/build/vulkan_lazy.sh $out x86_64-w64-mingw32-g++ -shared "${objs[@]}" "${libs[@]}" > $out/lazy.log 2>&1 || { tail -30 $out/lazy.log; exit 1; }
one -shared -o $out/kgnr.dll "${objs[@]}" $out/vulkan_lazy_s.o $out/vulkan_lazy_c.o "${libs[@]}" 2>&1 | head -30
ls -la $out/kgnr.dll
