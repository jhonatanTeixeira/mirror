// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2019 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include <algorithm>
#include <array>
#include <condition_variable>
#include <cstddef>
#include <functional>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <queue>

#include "video_core/renderer_vulkan/smart_cache.h"
#include "video_core/renderer_vulkan/smart_frame_skip.h"
#include "video_core/renderer_vulkan/vk_master_semaphore.h"
#include "video_core/vulkan_common/vulkan_wrapper.h"

import common.alignment;
import common.types;
import common.settings;

namespace VideoCommon {
template <typename Trait>
class QueryCacheBase;
}

namespace Vulkan {

class CommandPool;
class Device;
class Framebuffer;
class GraphicsPipeline;
class StateTracker;

struct QueryCacheParams;

/// The scheduler abstracts command buffer and fence management with an interface that's able to do
/// OpenGL-like operations on Vulkan command buffers.
class Scheduler {
public:
    explicit Scheduler(const Device& device, StateTracker& state_tracker);
    ~Scheduler();

    /// Sends the current execution context to the GPU.
    u64 Flush(VkSemaphore signal_semaphore = {}, VkSemaphore wait_semaphore = {});

    /// Sends the current execution context to the GPU and waits for it to complete.
    void Finish(VkSemaphore signal_semaphore = {}, VkSemaphore wait_semaphore = {});

    /// Waits for the worker thread to finish executing everything. After this function returns it's
    /// safe to touch worker resources.
    void WaitWorker();

    /// Sends currently recorded work to the worker thread.
    void DispatchWork();

    /// Requests to begin a renderpass.
    void RequestRenderpass(const Framebuffer* framebuffer);

    /// Requests to begin a renderpass whose render area covers at least the given extent.
    void RequestRenderpass(const Framebuffer* framebuffer, VkExtent2D render_area);

    /// Defers a full-attachment color clear so it becomes the next render pass.
    bool DeferColorClear(const Framebuffer* framebuffer, u32 rt_slot, const VkClearValue& value);

    /// Defers a full depth/stencil clear so it becomes the next render pass.
    bool DeferDepthStencilClear(const Framebuffer* framebuffer, const VkClearValue& value);

    /// Realizes any pending deferred clear before its framebuffer can be moved or freed.
    void FlushDeferredClear();

    /// Requests the current execution context to be able to execute operations only allowed outside
    /// of a renderpass.
    void RequestOutsideRenderPassOperationContext();

    /// Returns true when a render pass is currently active in the scheduler state.
    bool IsRenderPassActive() const {
        return state.renderpass != VK_NULL_HANDLE;
    }

    /// Defers a fragment barrier until a later draw depends on the work recorded before it.
    void RequestFragmentBarrier() {
        if (state.renderpass) {
            pending_fragment_barrier = true;
        }
    }

    /// Defers a full memory barrier to the end of the active render pass. Returns false when no
    /// render pass is active and the caller has to record the barrier itself.
    bool DeferMemoryBarrier() {
        if (!state.renderpass) {
            return false;
        }
        pending_fragment_barrier = true;
        pending_memory_barrier = true;
        return true;
    }

    /// Returns true when a fragment barrier is waiting to be resolved by the next draw.
    bool HasPendingFragmentBarrier() const {
        return pending_fragment_barrier;
    }

    /// Ends the render pass for a pending fragment barrier when the next draw depends on prior work.
    void ResolveFragmentBarrier(bool depends_on_prior_work) {
        if (pending_fragment_barrier && (depends_on_prior_work || renderpass_has_side_effects)) {
            EndRenderPass();
        }
        pending_fragment_barrier = false;
    }

    /// Notes that a draw in the current render pass writes memory.
    void MarkRenderPassSideEffects() {
        renderpass_has_side_effects = true;
    }

    /// True when a pending fragment barrier orders prior work of the render pass.
    bool FragmentBarrierDependsOnPass(bool depends_on_prior_work) const {
        return pending_fragment_barrier && (depends_on_prior_work || renderpass_has_side_effects);
    }

    /// True when the active render pass has no attachments and only wrote storage images, so a
    /// fragment barrier inside it orders everything a same-pixel access depends on.
    bool CanBarrierInRenderPass() const {
        return state.renderpass && num_renderpass_images == 0 && !renderpass_writes_buffers;
    }

    /// Emits a pending fragment barrier inside the active render pass.
    void FragmentBarrierInRenderPass();

    void MarkRenderPassBufferWrites() {
        renderpass_writes_buffers = true;
    }

    void MarkRenderPassStorageImage(VkImage image);

    bool RenderPassWritesStorageImage(VkImage image) const {
        return std::find(renderpass_storage_images.begin(),
                         renderpass_storage_images.begin() + num_renderpass_storage_images,
                         image) != renderpass_storage_images.begin() + num_renderpass_storage_images;
    }

    /// Update the pipeline to the current execution context.
    bool UpdateGraphicsPipeline(GraphicsPipeline* pipeline);

    /// Update the rescaling state. Returns true if the state has to be updated.
    bool UpdateRescaling(bool is_rescaling);

    /// Returns true when the descriptor buffer chunk has to be bound into the command buffer.
    bool UpdateDescriptorBufferChunk(u32 descriptor_chunk);

    /// Invalidates current command buffer state except for render passes
    void InvalidateState();

    /// Remembers a draw or dispatch of the current submission for GPU stall reports
    void NoteGpuWork(char kind, u64 hash, u64 hash2 = 0) {
        if (pending_work.size() < MAX_PENDING_WORK) {
            pending_work.push_back({kind, hash, hash2, 0});
        } else {
            ++pending_work_dropped;
        }
    }

    /// Size of the last noted work: vertices times instances, workgroups, or ~0 when indirect
    void SetGpuWorkSize(u64 size) {
        if (!pending_work.empty() && pending_work_dropped == 0) {
            pending_work.back().size = (std::max)(pending_work.back().size, size);
        }
    }

    [[nodiscard]] SmartFrameSkip& FrameSkip() noexcept {
        return frame_skip;
    }

    [[nodiscard]] SmartCache& RenderCache() noexcept {
        return smart_cache;
    }

    /// Assigns the query cache.
    void SetQueryCache(VideoCommon::QueryCacheBase<QueryCacheParams>& query_cache_) {
        query_cache = &query_cache_;
    }

    // Registers a callback to perform on queue submission.
    void RegisterOnSubmit(std::function<void()>&& func) {
        on_submit = std::move(func);
    }

    /// Send work to a separate thread.
    template <typename T>
        requires std::is_invocable_v<T, vk::CommandBuffer, vk::CommandBuffer>
    void RecordWithUploadBuffer(T&& command) {
        if (chunk->Record(command)) {
            return;
        }
        DispatchWork();
        (void)chunk->Record(command);
    }

    template <typename T>
        requires std::is_invocable_v<T, vk::CommandBuffer>
    void Record(T&& c) {
        this->RecordWithUploadBuffer(
            [command = std::move(c)](vk::CommandBuffer cmdbuf, vk::CommandBuffer) {
                command(cmdbuf);
            });
    }

    /// Returns the current command buffer tick.
    [[nodiscard]] u64 CurrentTick() const noexcept {
        return master_semaphore->CurrentTick();
    }

    /// Returns true when a tick has been triggered by the GPU.
    [[nodiscard]] bool IsFree(u64 tick) const noexcept {
        return master_semaphore->IsFree(tick);
    }

    /// Waits for the given GPU tick, optionally pacing frames.
    void Wait(u64 tick, double target_fps = 0.0) {
        if (tick > 0) {
            if (tick >= master_semaphore->CurrentTick()) {
                Flush();
            }
            master_semaphore->Wait(tick);
        }
        if (Settings::values.use_speed_limit.GetValue() && target_fps > 0.0) {
            auto now = std::chrono::steady_clock::now();
            if (last_target_fps != target_fps) {
                frame_interval = std::chrono::duration_cast<std::chrono::steady_clock::duration>(std::chrono::duration<double>(1.0 / target_fps));
                max_frame_count = static_cast<int>(0.1 * target_fps);
                last_target_fps = target_fps;
                frame_counter = 0;
                start_time = now;
            }
            frame_counter++;
            auto target_time = start_time + frame_interval * frame_counter;
            if (target_time >= now) {
                constexpr auto spin_tail = std::chrono::milliseconds(1);
                auto sleep_time = target_time - now;
                if (sleep_time > spin_tail * 2) {
                    std::this_thread::sleep_for(sleep_time - spin_tail);
                }
                while (std::chrono::steady_clock::now() < target_time) {
                    std::this_thread::yield();
                }
            } else if (frame_counter > max_frame_count) {
                frame_counter = 0;
                start_time = now;
            }
        }
    }

    /// Returns the master timeline semaphore.
    [[nodiscard]] MasterSemaphore& GetMasterSemaphore() const noexcept {
        return *master_semaphore;
    }

    std::mutex submit_mutex;

private:
    class Command {
    public:
        virtual ~Command() = default;

        virtual void Execute(vk::CommandBuffer cmdbuf, vk::CommandBuffer upload_cmdbuf) const = 0;

        Command* GetNext() const {
            return next;
        }

        void SetNext(Command* next_) {
            next = next_;
        }

    private:
        Command* next = nullptr;
    };

    template <typename T>
    class TypedCommand final : public Command {
    public:
        explicit TypedCommand(T&& command_) : command{std::move(command_)} {}
        ~TypedCommand() override = default;

        TypedCommand(TypedCommand&&) = delete;
        TypedCommand& operator=(TypedCommand&&) = delete;

        void Execute(vk::CommandBuffer cmdbuf, vk::CommandBuffer upload_cmdbuf) const override {

            command(cmdbuf, upload_cmdbuf);
        }

    private:
        T command;
    };

    class CommandChunk final {
    public:
        void ExecuteAll(vk::CommandBuffer cmdbuf, vk::CommandBuffer upload_cmdbuf);

        template <typename T>
        bool Record(T& command) {
            using FuncType = TypedCommand<T>;
            static_assert(sizeof(FuncType) < sizeof(data), "Lambda is too large");

            command_offset = Common::AlignUp(command_offset, alignof(FuncType));
            if (command_offset > sizeof(data) - sizeof(FuncType)) {
                return false;
            }
            Command* const current_last = last;
            last = new (data.data() + command_offset) FuncType(std::move(command));

            if (current_last) {
                current_last->SetNext(last);
            } else {
                first = last;
            }
            command_offset += sizeof(FuncType);
            return true;
        }

        void MarkSubmit() {
            submit = true;
        }

        bool Empty() const {
            return command_offset == 0;
        }

        bool HasSubmit() const {
            return submit;
        }

        struct Mark {
            Command* last = nullptr;
            size_t command_offset = 0;
        };

        Mark GetMark() const {
            return {last, command_offset};
        }

        /// Drops every command recorded after the mark
        void Rollback(const Mark& mark) {
            Command* command = mark.last ? mark.last->GetNext() : first;
            while (command != nullptr) {
                Command* const next = command->GetNext();
                command->~Command();
                command = next;
            }
            last = mark.last;
            if (last) {
                last->SetNext(nullptr);
            } else {
                first = nullptr;
            }
            command_offset = mark.command_offset;
        }

    private:
        Command* first = nullptr;
        Command* last = nullptr;

        size_t command_offset = 0;
        bool submit = false;
        alignas(std::max_align_t) std::array<u8, 0x8000> data{};
    };

    struct State {
        VkRenderPass renderpass{};
        VkFramebuffer framebuffer{};
        VkExtent2D render_area = {0, 0};
        GraphicsPipeline* graphics_pipeline = nullptr;
        bool is_rescaling = false;
        bool rescaling_defined = false;
        bool needs_state_enable_refresh = false;
        u32 descriptor_buffer_chunk = 0;
        bool descriptor_buffer_bound = false;
    };

    struct DeferredClear {
        const Framebuffer* framebuffer = nullptr;
        u32 color_clear_mask = 0;
        std::array<VkClearValue, 8> color_values{};
        bool depth_stencil = false;
        VkClearValue depth_stencil_value{};
    };

    /// Begins a render pass for the given framebuffer, optionally with clear values.
    void BeginRenderPassImpl(const Framebuffer* framebuffer, VkRenderPass renderpass,
                             const VkClearValue* clear_values, u32 clear_value_count);
    void BeginRenderPassImpl(const Framebuffer* framebuffer, VkRenderPass renderpass,
                             const VkClearValue* clear_values, u32 clear_value_count,
                             VkExtent2D render_area);

    /// If a deferred clear is pending.
    void RealizeDeferredClear();

    void WorkerThread(std::stop_token stop_token);

    void AllocateWorkerCommandBuffer();

    u64 SubmitExecution(VkSemaphore signal_semaphore, VkSemaphore wait_semaphore);

    void AllocateNewContext();

    void EndPendingOperations();

    void EndRenderPass();

    void AcquireNewChunk();

    const Device& device;
    StateTracker& state_tracker;

    std::unique_ptr<MasterSemaphore> master_semaphore;
    std::unique_ptr<CommandPool> command_pool;

    VideoCommon::QueryCacheBase<QueryCacheParams>* query_cache = nullptr;

    SmartFrameSkip frame_skip;
    SmartCache smart_cache;
    CommandChunk::Mark pass_mark;
    u64 chunk_serial = 0;
    u64 pass_chunk_serial = 0;

    struct GpuWork {
        char kind;
        u64 hash;
        u64 hash2;
        u64 size;
    };
    static constexpr size_t MAX_PENDING_WORK = 4096;
    static constexpr size_t MAX_WORK_LOG = 32;
    struct SubmittedWork {
        u64 tick;
        std::vector<GpuWork> work;
        size_t dropped;
    };
    void LogSubmittedWork(u64 tick);
    void ReportStall(u64 tick);
    std::vector<GpuWork> pending_work;
    size_t pending_work_dropped = 0;
    std::mutex work_log_mutex;
    std::deque<SubmittedWork> work_log;
    u32 pending_clear_mask = 0;

    vk::CommandBuffer current_cmdbuf;
    vk::CommandBuffer current_upload_cmdbuf;

    DeferredClear deferred_clear;

    std::unique_ptr<CommandChunk> chunk;
    std::function<void()> on_submit;

    State state;

    u32 num_renderpass_images = 0;
    bool pending_fragment_barrier = false;
    bool pending_memory_barrier = false;
    bool renderpass_has_side_effects = false;
    bool renderpass_writes_buffers = false;
    std::array<VkImage, 8> renderpass_storage_images{};
    size_t num_renderpass_storage_images = 0;
    std::array<VkImage, 9> renderpass_images{};
    std::array<VkImageSubresourceRange, 9> renderpass_image_ranges{};

    std::queue<std::unique_ptr<CommandChunk>> work_queue;
    std::vector<std::unique_ptr<CommandChunk>> chunk_reserve;
    std::mutex execution_mutex;
    std::mutex reserve_mutex;
    std::mutex queue_mutex;
    std::condition_variable_any event_cv;
    std::jthread worker_thread;

    std::chrono::steady_clock::duration frame_interval{};
    std::chrono::steady_clock::time_point start_time{};
    double last_target_fps{};
    u64 max_frame_count{};
    u64 frame_counter{};
};

} // namespace Vulkan
