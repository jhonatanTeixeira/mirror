// GPUPROF: temporary GPU timestamp instrumentation, not for commit.
#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <mutex>
#include <source_location>
#include <string>
#include <unordered_map>
#include <vector>

#include "common/logging.h"
#include "video_core/vulkan_common/vulkan_device.h"
#include "video_core/vulkan_common/vulkan_wrapper.h"

namespace Vulkan::GpuProf {

enum Tag : u8 { Free = 0, Submit = 1, Fsr = 2, Present = 3, Rp = 4, LsfgShared = 5, LsfgGen = 6 };

struct Agg {
    double ns{};
    u32 n{};
};

struct State {
    static constexpr u32 N = 8192;
    static constexpr u32 LAG = 4096;
    const Device* dev{};
    vk::QueryPool pool;
    PFN_vkCmdWriteTimestamp write{};
    double period_ns{};
    u32 next{};
    u32 cur_submit{};
    std::array<u8, N> tag{};
    std::array<std::string, N> slot_key{};
    std::unordered_map<std::string, Agg> rp;
    double rp_ns{};
    u32 cur_rp{~0U};
    std::string cur_key;
    double busy_ns{}, fsr_ns{}, present_ns{}, lsfg_shared_ns{}, lsfg_gen_ns{};
    u32 lsfg_shareds{}, lsfg_gens{};
    u64 first_ts{~0ULL}, last_ts{};
    u32 submits{}, fsrs{}, presents{};
    std::atomic<u32> frames{0};
    std::chrono::steady_clock::time_point last_log{std::chrono::steady_clock::now()};
};

struct EndStats {
    std::mutex mutex;
    std::unordered_map<std::string, u32> counts;
};

inline EndStats& E() {
    static EndStats e;
    return e;
}

inline void NoteEnd(std::source_location loc) {
    std::string file = loc.file_name();
    file = file.substr(file.find_last_of('/') + 1);
    EndStats& e = E();
    std::scoped_lock lk{e.mutex};
    ++e.counts[file + ":" + std::to_string(loc.line())];
}

inline void NoteKey(const std::string& key) {
    EndStats& e = E();
    std::scoped_lock lk{e.mutex};
    ++e.counts[key];
}

inline State& S() {
    static State s;
    return s;
}

inline void Init(const Device& device) {
    State& s = S();
    if (s.dev) {
        return;
    }
    s.dev = &device;
    s.period_ns = device.GetPhysical().GetProperties().limits.timestampPeriod;
    s.write = reinterpret_cast<PFN_vkCmdWriteTimestamp>(device.GetDispatchLoader().vkGetDeviceProcAddr(
        *device.GetLogical(), "vkCmdWriteTimestamp"));
    s.pool = device.GetLogical().CreateQueryPool({
        .sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
        .pNext = nullptr,
        .flags = 0,
        .queryType = VK_QUERY_TYPE_TIMESTAMP,
        .queryCount = State::N * 2,
        .pipelineStatistics = 0,
    });
    LOG_INFO(Render_Vulkan, "GPUPROF init period_ns={} write={}", s.period_ns, s.write != nullptr);
}

inline void Log() {
    State& s = S();
    const auto now = std::chrono::steady_clock::now();
    const double secs = std::chrono::duration<double>(now - s.last_log).count();
    if (secs < 2.0) {
        return;
    }
    const u32 frames = s.frames.exchange(0);
    const double wall_ms = s.last_ts > s.first_ts ? (s.last_ts - s.first_ts) * s.period_ns / 1e6 : 0.0;
    const double busy_ms = s.busy_ns / 1e6;
    LOG_INFO(Render_Vulkan,
             "GPUPROF fps={:.1f} submits={} gpu_busy_ms={:.0f} span_ms={:.0f} util={:.0f}% "
             "gpu_ms_per_frame={:.1f} fsr_ms={:.2f} present_ms={:.2f}",
             frames / secs, s.submits, busy_ms, wall_ms, wall_ms > 0 ? 100.0 * busy_ms / wall_ms : 0.0,
             frames ? busy_ms / frames : 0.0, s.fsrs ? s.fsr_ns / 1e6 / s.fsrs : 0.0,
             s.presents ? s.present_ns / 1e6 / s.presents : 0.0);
    if (s.lsfg_shareds || s.lsfg_gens) {
        LOG_INFO(Render_Vulkan,
                 "GPUPROF lsfg shared_ms={:.2f} x{:.1f}/s gen_ms={:.2f} x{:.1f}/s total_ms_per_s={:.0f}",
                 s.lsfg_shareds ? s.lsfg_shared_ns / 1e6 / s.lsfg_shareds : 0.0, s.lsfg_shareds / secs,
                 s.lsfg_gens ? s.lsfg_gen_ns / 1e6 / s.lsfg_gens : 0.0, s.lsfg_gens / secs,
                 (s.lsfg_shared_ns + s.lsfg_gen_ns) / 1e6 / secs);
    }
    std::vector<std::pair<std::string, Agg>> v(s.rp.begin(), s.rp.end());
    std::sort(v.begin(), v.end(), [](auto& a, auto& b) { return a.second.ns > b.second.ns; });
    const double f = frames ? frames : 1.0;
    LOG_INFO(Render_Vulkan, "GPUPROF rp_total_ms_per_frame={:.1f} outside_rp_ms_per_frame={:.1f} rp_kinds={}",
             s.rp_ns / 1e6 / f, (s.busy_ns - s.rp_ns) / 1e6 / f, v.size());
    for (size_t i = 0; i < std::min<size_t>(v.size(), 14); ++i) {
        LOG_INFO(Render_Vulkan, "GPUPROF rp {:>6.2f} ms/frame {:>5.1f} passes/frame  {}",
                 v[i].second.ns / 1e6 / f, v[i].second.n / f, v[i].first);
    }
    {
        EndStats& e = E();
        std::scoped_lock lk{e.mutex};
        std::vector<std::pair<std::string, u32>> ends(e.counts.begin(), e.counts.end());
        std::sort(ends.begin(), ends.end(), [](auto& a, auto& b) { return a.second > b.second; });
        for (size_t i = 0; i < std::min<size_t>(ends.size(), 24); ++i) {
            LOG_INFO(Render_Vulkan, "GPUPROF end {:>6.1f}/frame  {}", ends[i].second / f, ends[i].first);
        }
        e.counts.clear();
    }
    s.rp.clear();
    s.rp_ns = 0;
    s.busy_ns = s.fsr_ns = s.present_ns = s.lsfg_shared_ns = s.lsfg_gen_ns = 0;
    s.lsfg_shareds = s.lsfg_gens = 0;
    s.first_ts = ~0ULL;
    s.last_ts = 0;
    s.submits = s.fsrs = s.presents = 0;
    s.last_log = now;
}

inline void Harvest(u32 slot) {
    State& s = S();
    if (s.tag[slot] == Free) {
        return;
    }
    std::array<u64, 4> r{};
    s.dev->GetLogical().GetQueryResults(*s.pool, slot * 2, 2, sizeof(r), r.data(), sizeof(u64) * 2,
                                        VK_QUERY_RESULT_64_BIT |
                                            VK_QUERY_RESULT_WITH_AVAILABILITY_BIT);
    if (r[1] && r[3] && r[2] >= r[0]) {
        const double dt = (r[2] - r[0]) * s.period_ns;
        switch (s.tag[slot]) {
        case Submit:
            s.busy_ns += dt;
            ++s.submits;
            s.first_ts = std::min(s.first_ts, r[0]);
            s.last_ts = std::max(s.last_ts, r[2]);
            break;
        case Fsr:
            s.fsr_ns += dt;
            ++s.fsrs;
            break;
        case Rp: {
            Agg& a = s.rp[s.slot_key[slot]];
            a.ns += dt;
            ++a.n;
            s.rp_ns += dt;
            break;
        }
        case Present:
            s.present_ns += dt;
            ++s.presents;
            break;
        case LsfgShared:
            s.lsfg_shared_ns += dt;
            ++s.lsfg_shareds;
            break;
        case LsfgGen:
            s.lsfg_gen_ns += dt;
            ++s.lsfg_gens;
            break;
        default:
            break;
        }
    }
    s.tag[slot] = Free;
    Log();
}

// Must be recorded outside a render pass.
inline u32 Begin(vk::CommandBuffer cmdbuf) {
    State& s = S();
    const u32 slot = s.next;
    s.next = (s.next + 1) % State::N;
    Harvest((slot + State::N - State::LAG) % State::N);
    Harvest(slot);
    cmdbuf.ResetQueryPool(*s.pool, slot * 2, 2);
    s.write(*cmdbuf, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, *s.pool, slot * 2);
    return slot;
}

inline void BeginRp(vk::CommandBuffer cmdbuf, std::string key) {
    State& s = S();
    s.cur_rp = Begin(cmdbuf);
    s.cur_key = std::move(key);
}

inline void EndRp(vk::CommandBuffer cmdbuf) {
    State& s = S();
    if (s.cur_rp == ~0U) {
        return;
    }
    s.write(*cmdbuf, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, *s.pool, s.cur_rp * 2 + 1);
    s.tag[s.cur_rp] = Rp;
    s.slot_key[s.cur_rp] = std::move(s.cur_key);
    s.cur_rp = ~0U;
}

inline void End(vk::CommandBuffer cmdbuf, u32 slot, Tag tag) {
    State& s = S();
    s.write(*cmdbuf, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, *s.pool, slot * 2 + 1);
    s.tag[slot] = tag;
}

} // namespace Vulkan::GpuProf
