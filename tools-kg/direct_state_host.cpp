// nr_d3d12_direct_state.hpp without its hooks, for a host that knows its own command lists (larp): in place of
// watching every D3D12 call of the program, the host says when a list it gave has run (kgnr_done), and sets its own
// state again after the network's commands (nothing is put back here).
#include "nr_d3d12_direct_state.hpp"

#include <mutex>
#include <unordered_map>

namespace nr::pe::d3d12_direct {
namespace {
std::mutex m;
std::unordered_map<ID3D12CommandList*, nr::gpu::Ticket> recordings;
thread_local int depth = 0;
}  // namespace

void host_ran(ID3D12CommandList* list) {
    nr::gpu::Ticket t;
    {
        std::lock_guard<std::mutex> l(m);
        const auto it = recordings.find(list);
        if (it == recordings.end()) return;
        t = std::move(it->second);
        recordings.erase(it);
    }
    std::lock_guard<std::mutex> l(t->mutex);
    t->ever_submitted = true;
    t->sealed = true;
}

bool install_hooks(ID3D12Device*, ID3D12GraphicsCommandList*, std::string*) { return true; }
bool in_record() { return depth != 0; }
void refresh_peer() {}
void note_command_signature(ID3D12CommandSignature*, const D3D12_COMMAND_SIGNATURE_DESC*) {}
bool ready(ID3D12Device*, ID3D12GraphicsCommandList* list, std::string*, bool* waiting) {
    if (waiting) *waiting = false;
    return list != nullptr;
}

Scope::Scope(ID3D12GraphicsCommandList* cl, bool restore) : cl_(cl), restore_(restore), entered_(true) { ++depth; }
Scope::~Scope() { release(); }
void Scope::release() {
    if (!entered_) return;
    entered_ = false;
    --depth;
    cl_ = nullptr;
    restore_ = false;
}

nr::gpu::Ticket book(ID3D12CommandList* list) {
    if (!list) return nullptr;
    std::lock_guard<std::mutex> l(m);
    auto& t = recordings[list];
    if (!t) t = std::make_shared<nr::gpu::Recording>();
    return t;
}
void own_list_opened(ID3D12GraphicsCommandList* list, ID3D12CommandAllocator*) { host_ran(list); }
bool completed(const nr::gpu::Ticket& t) { return t && t->strict_ready(); }
void note_execution(ID3D12CommandQueue*, UINT, ID3D12CommandList* const*) {}
void begin_split_execution() {}
void end_split_execution(ID3D12CommandQueue*, UINT, ID3D12CommandList* const*) {}
void seal(const nr::gpu::Ticket& t) { if (t) t->seal(); }
void invalidate(const nr::gpu::Ticket& t) { if (t) t->seal(); }
ID3D12CommandQueue* last_direct_queue() { return nullptr; }
bool hooks_installed() { return true; }
uint64_t host_table_replays() { return 0; }
uint64_t nr_set_heap_count() { return 0; }
uint64_t nr_set_table_count() { return 0; }
void reset_counters() {}
size_t tracked_list_count() { return 0; }
size_t tracked_recording_count() {
    std::lock_guard<std::mutex> l(m);
    return recordings.size();
}
size_t tracked_queue_fence_count() { return 0; }
}  // namespace nr::pe::d3d12_direct
