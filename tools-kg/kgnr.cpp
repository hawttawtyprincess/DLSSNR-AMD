// kgnr.dll: this project's network for larp, recorded into larp's own command list on its own device (the D3D12
// passthrough): no Vulkan device, no shared textures, no second queue and no fence between them. RX 9000 and RX 7000.
//
// Settings: dlssnr-amd.ini beside this DLL ([DlssNr], [Network]), read again when it changes. Data: dlssnr-amd\ beside
// it (shaders, models, aco\).
#include "nr_asi_wilsjo2.hpp"
#include "nr_d3d12_passthrough.hpp"
#include "nr_d3d12_passthrough_backend.hpp"
#include "nr_d3d12_passthrough_net.hpp"
#include "nr_dlssnr_model.hpp"
#include "nr_pe_config.hpp"
#include "nr_pe_log.hpp"

#include <d3d12.h>
#include <windows.h>

#include <atomic>
#include <cstdio>
#include <mutex>
#include <string>

namespace nr::pe::menu { void install() {} }   // the project's own menu is not built in
namespace nr::pe::d3d12_direct { void host_ran(ID3D12CommandList* list); }

namespace {
namespace direct = nr::pe::d3d12_passthrough;

std::mutex m;
nr::pe::Config config;
nr::wilsjo2::Settings settings;
std::string config_path;
nr::asi::Wilsjo2Owner* owner = nullptr;
std::atomic<uint64_t> ran{0}, passed{0};

void take_settings() {
    const nr::Controls& c = config.controls;
    nr::wilsjo2::Settings s;
    s.run_before_sr = true;
    s.passes = uint32_t(c.passes);
    s.unlock_passes = config.unlock_passes;
    s.colour_limit = config.colour_limit;
    s.style = uint32_t(c.style);
    s.intensity = c.intensity;
    s.local_structure = c.local_structure;
    s.local_tone = c.local_tone;
    s.skin_structure = c.skin_structure;
    s.auto_mask = c.automatic_mask;
    s.history_strength = config.history;
    s.noise_every_frame = c.noise_every_frame;
    s.transfer_strength = c.detail_strength;
    s.colour_strength = c.colour_strength;
    s.max_ratio = c.max_ratio;
    s.transfer = c.transfer == 1 ? 3 : c.transfer == 2 ? 4 : 1;   // edge-aware, classic, matched residual
    s.classic_scaler = uint32_t(c.classic_scaler);
    s.downscale = config.downscale;
    s.working_scale = config.model_scale;
    s.white_point_scale = config.white_point;
    s.white_point_source = 0;   // the white point above: larp has no exposure to give
    settings = s;
}
}  // namespace

extern "C" {

struct KgnrFrame {
    uint32_t size;   // sizeof(KgnrFrame), checked
    ID3D12Device* device;
    ID3D12GraphicsCommandList* list;   // open; its compute state is left changed
    ID3D12Resource* colour;            // in UNORDERED_ACCESS, read and written in place
    uint32_t width, height;
    uint32_t guide_width, guide_height;   // the part of the depth and motion vectors in use, from (0, 0)
    ID3D12Resource* motion;
    uint32_t motion_state;
    ID3D12Resource* depth;
    uint32_t depth_state;
    uint32_t depth_inverted;
    float motion_scale_x, motion_scale_y;
    uint32_t reset;
    uint32_t linear_hdr;
};

__declspec(dllexport) uint32_t kgnr_abi() { return 2; }

// Reads the settings and starts the log. 1: on.
__declspec(dllexport) int kgnr_open() {
    std::lock_guard<std::mutex> l(m);
    const std::string folder = nr::pe::module_folder();
    if (folder.empty()) return 0;
    nr::pe::log("[nr] kgnr.dll (larp, build %s) loaded from %s", NR_BUILD_STAMP, folder.c_str());
    config_path = folder + "\\dlssnr-amd.ini";
    config.load(config_path);
    take_settings();
    nr::pe::configure_network(folder);
    direct::start();
    direct::set_net_planner(
        [](uint32_t w, uint32_t h, int model, bool optimized, nr::D3d12NetPlan* out, std::string* why) {
            return nr::plan_d3d12_network(nr::pe::module_folder(), w, h, optimized, out, why, model, direct::arch());
        },
        &nr::d3d12_net_controls, &nr::dlssnr::frame_network);
    nr::dlssnr::set_d3d12_backend(&direct::evaluate_backend);
    return config.controls.enabled ? 1 : 0;
}

// Records the network on the frame. 1: recorded; 0: the frame is as it was (the network is being built, off, refused).
__declspec(dllexport) int kgnr_record(const KgnrFrame* f) {
    if (!f || f->size != sizeof(KgnrFrame) || !f->device || !f->list || !f->colour) return 0;
    std::lock_guard<std::mutex> l(m);
    if (!config_path.empty() && config.reload(config_path)) take_settings();
    nr::asi::wilsjo2_tick();
    if (!config.controls.enabled) { ++passed; return 0; }
    if (!owner) owner = nr::asi::wilsjo2_owner();
    nr::asi::Wilsjo2Frame w;
    w.depth = f->depth;
    w.motion = f->motion;
    w.depth_state = D3D12_RESOURCE_STATES(f->depth_state);
    w.motion_state = D3D12_RESOURCE_STATES(f->motion_state);
    // NVSDK_NGX_DLSS_Feature_Flags: HDR, vectors at the render size, reversed depth
    w.flags = (f->linear_hdr ? 1u : 0u) | 2u | (f->depth_inverted ? 8u : 0u);
    w.hdr = w.hdr_before = f->linear_hdr != 0;
    w.reset = f->reset != 0;
    w.depth_rect = w.motion_rect = {0, 0, f->guide_width, f->guide_height};
    w.mv_x = f->motion_scale_x;
    w.mv_y = f->motion_scale_y;
    const bool ok = nr::asi::wilsjo2_run(f->list, f->device, *owner, w, settings, f->colour, f->width, f->height, true);
    (ok ? ran : passed)++;
    return ok ? 1 : 0;
}

// `list`, given to kgnr_record, has run on the card (or never will).
__declspec(dllexport) void kgnr_done(ID3D12GraphicsCommandList* list) { nr::pe::d3d12_direct::host_ran(list); }

// Lets the network and its memory go; the next frame makes them again.
__declspec(dllexport) void kgnr_release() {
    std::lock_guard<std::mutex> l(m);
    if (owner) nr::asi::wilsjo2_release(owner);
    owner = nullptr;
}

// One line for larp's log.
__declspec(dllexport) int kgnr_status(char* out, int bytes) {
    if (!out || bytes <= 0) return 0;
    const direct::Status s = direct::status();
    const direct::PassthroughNetStatus n = direct::backend_net_status();
    return std::snprintf(out, size_t(bytes), "%s; %s; %llu frames run, %llu passed through; network GPU %.2f ms, stage %.2f ms at %ux%u; log %s",
                         s.network.c_str(), s.backend.c_str(), (unsigned long long)ran.load(), (unsigned long long)passed.load(),
                         n.gpu_ms, n.stage_ms, n.nr_w, n.nr_h, nr::pe::log_path());
}

__declspec(dllexport) void kgnr_gpu_ms(float* total, float* model) {
    const direct::PassthroughNetStatus n = direct::backend_net_status();
    if (total) *total = n.gpu_ms + n.stage_ms;
    if (model) *model = n.gpu_ms;
}

}  // extern "C"

BOOL APIENTRY DllMain(HMODULE module, DWORD reason, LPVOID) {
    if (reason == DLL_PROCESS_ATTACH) {
        DisableThreadLibraryCalls(module);
        nr::pe::set_module(module);
    }
    return TRUE;
}
