// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2021 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include <algorithm>
#include <cstring>
#include <iostream>
#include <span>

#include <boost/container/small_vector.hpp>
#include <boost/container/static_vector.hpp>
#include <format>

#include "video_core/renderer_vulkan/pipeline_helper.h"

#include "video_core/renderer_vulkan/maxwell_to_vk.h"
#include "video_core/renderer_vulkan/pipeline_statistics.h"
#include "video_core/renderer_vulkan/vk_buffer_cache.h"
#include "video_core/renderer_vulkan/vk_graphics_pipeline.h"
#include "video_core/renderer_vulkan/vk_render_pass_cache.h"
#include "video_core/renderer_vulkan/vk_scheduler.h"
#include "video_core/renderer_vulkan/vk_texture_cache.h"
#include "video_core/renderer_vulkan/vk_update_descriptor.h"
#include "video_core/shader_notify.h"
#include "video_core/texture_cache/texture_cache.h"
#include "video_core/vulkan_common/vulkan_device.h"
#include "video_core/gpu_logging/gpu_logging.h"

#ifdef NDEBUG
#define LAMBDA_FORCEINLINE
#elif defined(_MSC_VER)
#define LAMBDA_FORCEINLINE [[msvc::forceinline]]
#elif defined(__GNUC__) || defined(__clang__)
#define LAMBDA_FORCEINLINE [[gnu::always_inline]]
#endif

import common.bit;
import common.hash;
import common.settings;

namespace Vulkan {
namespace {
using boost::container::small_vector;
using boost::container::static_vector;
using Shader::ImageBufferDescriptor;
using Shader::Backend::SPIRV::NUM_POINTER_WINDOW_WORDS;
using Shader::Backend::SPIRV::RENDERAREA_LAYOUT_OFFSET;
using Shader::Backend::SPIRV::RESCALING_LAYOUT_DOWN_FACTOR_OFFSET;
using Shader::Backend::SPIRV::RESCALING_LAYOUT_WORDS_OFFSET;
using Tegra::Texture::TexturePair;
using VideoCore::Surface::PixelFormat;
using VideoCore::Surface::PixelFormatFromDepthFormat;
using VideoCore::Surface::PixelFormatFromRenderTargetFormat;

constexpr size_t NUM_STAGES = Maxwell::MaxShaderStage;

DescriptorLayoutBuilder MakeBuilder(const Device& device, std::span<const Shader::Info> infos) {
    DescriptorLayoutBuilder builder{device};
    for (size_t index = 0; index < infos.size(); ++index) {
        static constexpr std::array stages{
            VK_SHADER_STAGE_VERTEX_BIT,
            VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT,
            VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT,
            VK_SHADER_STAGE_GEOMETRY_BIT,
            VK_SHADER_STAGE_FRAGMENT_BIT,
        };
        builder.Add(infos[index], stages.at(index));
    }
    return builder;
}

template <class StencilFace>
VkStencilOpState GetStencilFaceState(const StencilFace& face) {
    return {
        .failOp = MaxwellToVK::StencilOp(face.ActionStencilFail()),
        .passOp = MaxwellToVK::StencilOp(face.ActionDepthPass()),
        .depthFailOp = MaxwellToVK::StencilOp(face.ActionDepthFail()),
        .compareOp = MaxwellToVK::ComparisonOp(face.TestFunc()),
        .compareMask = 0,
        .writeMask = 0,
        .reference = 0,
    };
}

bool SupportsPrimitiveRestart(VkPrimitiveTopology topology) {
    static constexpr std::array unsupported_topologies{
        VK_PRIMITIVE_TOPOLOGY_POINT_LIST,
        VK_PRIMITIVE_TOPOLOGY_LINE_LIST,
        VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
        VK_PRIMITIVE_TOPOLOGY_LINE_LIST_WITH_ADJACENCY,
        VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST_WITH_ADJACENCY,
        VK_PRIMITIVE_TOPOLOGY_PATCH_LIST,
        // VK_PRIMITIVE_TOPOLOGY_QUAD_LIST_EXT,
    };
    return std::ranges::find(unsupported_topologies, topology) == unsupported_topologies.end();
}

bool IsLine(VkPrimitiveTopology topology) {
    static constexpr std::array line_topologies{
        VK_PRIMITIVE_TOPOLOGY_LINE_LIST, VK_PRIMITIVE_TOPOLOGY_LINE_STRIP,
        // VK_PRIMITIVE_TOPOLOGY_LINE_LOOP_EXT,
    };
    return std::ranges::find(line_topologies, topology) != line_topologies.end();
}

VkViewportSwizzleNV UnpackViewportSwizzle(u16 swizzle) {
    union Swizzle {
        u32 raw;
        BitField<0, 3, Maxwell::ViewportSwizzle> x;
        BitField<4, 3, Maxwell::ViewportSwizzle> y;
        BitField<8, 3, Maxwell::ViewportSwizzle> z;
        BitField<12, 3, Maxwell::ViewportSwizzle> w;
    };
    const Swizzle unpacked{swizzle};
    return VkViewportSwizzleNV{
        .x = MaxwellToVK::ViewportSwizzle(unpacked.x),
        .y = MaxwellToVK::ViewportSwizzle(unpacked.y),
        .z = MaxwellToVK::ViewportSwizzle(unpacked.z),
        .w = MaxwellToVK::ViewportSwizzle(unpacked.w),
    };
}

PixelFormat DecodeFormat(u8 encoded_format) {
    const auto format{static_cast<Tegra::RenderTargetFormat>(encoded_format)};
    if (format == Tegra::RenderTargetFormat::NONE) {
        return PixelFormat::Invalid;
    }
    return PixelFormatFromRenderTargetFormat(format);
}

RenderPassKey MakeRenderPassKey(const FixedPipelineState& state, const Device& device) {
    RenderPassKey key{};
    std::ranges::transform(state.color_formats, key.color_formats.begin(), DecodeFormat);
    if (state.depth_enabled != 0) {
        const auto depth_format{static_cast<Tegra::DepthFormat>(state.depth_format.Value())};
        key.depth_format = PixelFormatFromDepthFormat(depth_format);
    } else {
        key.depth_format = PixelFormat::Invalid;
    }
    key.samples = MaxwellToVK::MsaaMode(state.msaa_mode);
    const bool has_color = std::ranges::any_of(key.color_formats, [](PixelFormat format) {
        return format != PixelFormat::Invalid;
    });
    key.resolve_color =
        key.samples != VK_SAMPLE_COUNT_1_BIT && has_color && device.IsTiler();
    return key;
}

size_t NumAttachments(const FixedPipelineState& state) {
    size_t num{};
    for (size_t index = 0; index < Maxwell::NumRenderTargets; ++index) {
        const auto format{static_cast<Tegra::RenderTargetFormat>(state.color_formats[index])};
        if (format != Tegra::RenderTargetFormat::NONE) {
            num = index + 1;
        }
    }
    return num;
}

template <typename Spec>
bool Passes(const std::array<vk::ShaderModule, NUM_STAGES>& modules,
            const std::array<Shader::Info, NUM_STAGES>& stage_infos) {
    for (size_t stage = 0; stage < NUM_STAGES; ++stage) {
        if (!Spec::enabled_stages[stage] && modules[stage]) {
            return false;
        }
        const auto& info{stage_infos[stage]};
        if constexpr (!Spec::has_storage_buffers) {
            if (!info.storage_buffers_descriptors.empty()) {
                return false;
            }
        }
        if constexpr (!Spec::has_texture_buffers) {
            if (!info.texture_buffer_descriptors.empty()) {
                return false;
            }
        }
        if constexpr (!Spec::has_image_buffers) {
            if (!info.image_buffer_descriptors.empty()) {
                return false;
            }
        }
        if constexpr (!Spec::has_images) {
            if (!info.image_descriptors.empty()) {
                return false;
            }
        }
    }
    return true;
}

using ConfigureFuncPtr = bool (*)(GraphicsPipeline*, bool);

template <typename Spec, typename... Specs>
ConfigureFuncPtr FindSpec(const std::array<vk::ShaderModule, NUM_STAGES>& modules,
                          const std::array<Shader::Info, NUM_STAGES>& stage_infos) {
    if constexpr (sizeof...(Specs) > 0) {
        if (!Passes<Spec>(modules, stage_infos)) {
            return FindSpec<Specs...>(modules, stage_infos);
        }
    }
    return GraphicsPipeline::MakeConfigureSpecFunc<Spec>();
}

struct SimpleVertexFragmentSpec {
    static constexpr std::array<bool, 5> enabled_stages{true, false, false, false, true};
    static constexpr bool has_storage_buffers = false;
    static constexpr bool has_texture_buffers = false;
    static constexpr bool has_image_buffers = false;
    static constexpr bool has_images = false;
};

struct SimpleVertexSpec {
    static constexpr std::array<bool, 5> enabled_stages{true, false, false, false, false};
    static constexpr bool has_storage_buffers = false;
    static constexpr bool has_texture_buffers = false;
    static constexpr bool has_image_buffers = false;
    static constexpr bool has_images = false;
};

struct SimpleStorageSpec {
    static constexpr std::array<bool, 5> enabled_stages{true, false, false, false, true};
    static constexpr bool has_storage_buffers = true;
    static constexpr bool has_texture_buffers = false;
    static constexpr bool has_image_buffers = false;
    static constexpr bool has_images = false;
};

struct SimpleImageSpec {
    static constexpr std::array<bool, 5> enabled_stages{true, false, false, false, true};
    static constexpr bool has_storage_buffers = false;
    static constexpr bool has_texture_buffers = false;
    static constexpr bool has_image_buffers = false;
    static constexpr bool has_images = true;
};

struct DefaultSpec {
    static constexpr std::array<bool, 5> enabled_stages{true, true, true, true, true};
    static constexpr bool has_storage_buffers = true;
    static constexpr bool has_texture_buffers = true;
    static constexpr bool has_image_buffers = true;
    static constexpr bool has_images = true;
};

ConfigureFuncPtr ConfigureFunc(const std::array<vk::ShaderModule, NUM_STAGES>& modules,
                               const std::array<Shader::Info, NUM_STAGES>& infos) {
    return FindSpec<SimpleVertexSpec, SimpleVertexFragmentSpec, SimpleStorageSpec, SimpleImageSpec,
                    DefaultSpec>(modules, infos);
}
} // Anonymous namespace

// TODO(crueter): This is the worst-formatted code I have EVER seen
GraphicsPipeline::GraphicsPipeline(
    Scheduler& scheduler_, BufferCache& buffer_cache_, TextureCache& texture_cache_,
    vk::PipelineCache& pipeline_cache_, VideoCore::ShaderNotify* shader_notify,
    const Device& device_, DescriptorPool& descriptor_pool,
    GuestDescriptorQueue& guest_descriptor_queue_, DescriptorBufferRing& descriptor_buffer_ring_,
    Common::ThreadWorker* worker_thread,
    PipelineStatistics* pipeline_statistics, RenderPassCache& render_pass_cache,
    const GraphicsPipelineCacheKey& key_, std::array<vk::ShaderModule, NUM_STAGES> stages,
    const std::array<const Shader::Info*, NUM_STAGES>& infos, float depth_range_scale_)
    : key{key_}, depth_range_scale{depth_range_scale_}, device{device_},
      texture_cache{texture_cache_}, buffer_cache{buffer_cache_},
      pipeline_cache(pipeline_cache_), scheduler{scheduler_},
      guest_descriptor_queue{guest_descriptor_queue_},
      descriptor_buffer_ring{descriptor_buffer_ring_}, spv_modules{std::move(stages)} {
    if (shader_notify) {
        shader_notify->MarkShaderBuilding();
    }
    for (size_t stage = 0; stage < NUM_STAGES; ++stage) {
        const Shader::Info* const info{infos[stage]};
        if (!info) {
            continue;
        }
        has_side_effects |= info->stores_global_memory ||
                            std::ranges::any_of(info->storage_buffers_descriptors,
                                                [](const auto& d) { return d.is_written; }) ||
                            std::ranges::any_of(info->image_buffer_descriptors,
                                                [](const auto& d) { return d.is_written; }) ||
                            std::ranges::any_of(info->image_descriptors,
                                                [](const auto& d) { return d.is_written; });
        const bool stage_reads_storage = info->uses_global_memory ||
                                         !info->storage_buffers_descriptors.empty() ||
                                         !info->image_buffer_descriptors.empty() ||
                                         !info->image_descriptors.empty();
        reads_storage |= stage_reads_storage;
        if (stage != NUM_STAGES - 1) {
            pre_fragment_reads_storage |= stage_reads_storage;
        }
        writes_buffers |= info->stores_global_memory ||
                          std::ranges::any_of(info->storage_buffers_descriptors,
                                              [](const auto& d) { return d.is_written; }) ||
                          std::ranges::any_of(info->image_buffer_descriptors,
                                              [](const auto& d) { return d.is_written; });
        uses_pointer_windows |= info->uses_pointer_windows;
        stage_infos[stage] = *info;
        enabled_uniform_buffer_masks[stage] = info->constant_buffer_mask;
        std::ranges::copy(info->constant_buffer_used_sizes, uniform_buffer_sizes[stage].begin());
        num_image_elements += Shader::NumDescriptors(info->texture_buffer_descriptors);
        num_image_elements += Shader::NumDescriptors(info->image_buffer_descriptors);
        num_textures += Shader::NumDescriptors(info->texture_descriptors);
        num_image_elements += Shader::NumDescriptors(info->texture_descriptors);
        num_image_elements += Shader::NumDescriptors(info->image_descriptors);
        for (const auto& desc : info->texture_descriptors) {
            uses_attribute_handle |= desc.cbuf_index == Shader::ATTRIBUTE_HANDLE_CBUF_INDEX;
        }
        num_descriptor_entries += NumDescriptorEntries(*info);
    }
    fragment_has_color0_output = stage_infos[NUM_STAGES - 1].stores_frag_color[0];
    // Without tessellation, geometry or viewport selection, viewport 0 bounds every fragment
    viewport_bounds_fragments = infos[0] && !infos[1] && !infos[2] && !infos[3] &&
                                !infos[0]->stores[Shader::IR::Attribute::ViewportIndex];

    DescriptorLayoutBuilder builder{MakeBuilder(device, stage_infos)};
    uses_push_descriptor = builder.CanUsePushDescriptor();
    uses_descriptor_buffer = builder.CanUseDescriptorBuffer() && descriptor_buffer_ring.IsValid();
    descriptor_set_layout =
        builder.CreateDescriptorSetLayout(uses_push_descriptor, uses_descriptor_buffer);
    if (uses_descriptor_buffer) {
        descriptor_buffer_layout = builder.MakeDescriptorBufferLayout(*descriptor_set_layout);
        if (!descriptor_buffer_ring.CanAllocate(descriptor_buffer_layout.size)) {
            LOG_WARNING(Render_Vulkan,
                        "Graphics pipeline {:016X} needs {} descriptor bytes per draw, falling back "
                        "to sets",
                        key.Hash(), descriptor_buffer_layout.size);
            uses_descriptor_buffer = false;
            descriptor_buffer_layout = {};
            descriptor_set_layout = builder.CreateDescriptorSetLayout(uses_push_descriptor);
        }
    }

    const VkDescriptorSetLayout set_layout{*descriptor_set_layout};
    pipeline_layout = builder.CreatePipelineLayout(set_layout);
    if (!uses_descriptor_buffer) {
        descriptor_update_template =
            builder.CreateTemplate(set_layout, *pipeline_layout, uses_push_descriptor);
        if (!uses_push_descriptor) {
            descriptor_allocator =
                descriptor_pool.Allocator(device, scheduler, set_layout, stage_infos);
        }
    }

    auto func{[this, shader_notify, &render_pass_cache, pipeline_statistics] {
        const VkRenderPass render_pass{render_pass_cache.Get(MakeRenderPassKey(key.state, device))};
        Validate();
        try {
            MakePipeline(render_pass);
        } catch (const vk::Exception& exception) {
            LOG_CRITICAL(Render_Vulkan, "Graphics pipeline build failed: {}", exception.what());
            std::scoped_lock lock{build_mutex};
            is_built = true;
            build_condvar.notify_one();
            if (shader_notify) {
                shader_notify->MarkShaderComplete();
            }
            return;
        }
        if (pipeline_statistics) {
            pipeline_statistics->Collect(device, *pipeline);
        }

        std::scoped_lock lock{build_mutex};
        is_built = true;
        build_condvar.notify_one();
        if (shader_notify) {
            shader_notify->MarkShaderComplete();
        }
    }};
    if (worker_thread) {
        worker_thread->QueueWork(std::move(func));
    } else {
        func();
    }
    configure_func = ConfigureFunc(spv_modules, stage_infos);
}

void GraphicsPipeline::AddTransition(GraphicsPipeline* transition) {
    transition_keys.push_back(transition->key);
    transitions.push_back(transition);
}

template <typename Spec>
bool GraphicsPipeline::ConfigureImpl(bool is_indexed) {
    boost::container::small_vector<VideoCommon::ImageViewInOut, 64> views;
    boost::container::small_vector<VideoCommon::SamplerId, 64> samplers;
    views.reserve(num_image_elements);
    samplers.reserve(num_textures);

    texture_cache.SynchronizeDescriptors(false);

    buffer_cache.SetUniformBuffersState(enabled_uniform_buffer_masks, &uniform_buffer_sizes);

    const auto& regs{maxwell3d->regs};
    const bool via_header_index{regs.sampler_binding == Maxwell::SamplerBinding::ViaHeaderBinding};
    std::array<GlobalMemoryWindow, Shader::NUM_POINTER_WINDOWS> pointer_windows{};
    if (uses_pointer_windows) {
        pointer_windows = ComputePointerWindows();
        pointer_window_words.fill(0);
    }
    const auto config_stage{[&](size_t stage) LAMBDA_FORCEINLINE {
        const Shader::Info& info{stage_infos[stage]};
        buffer_cache.UnbindGraphicsStorageBuffers(stage);
        if constexpr (Spec::has_storage_buffers) {
            size_t ssbo_index{};
            for (const auto& desc : info.storage_buffers_descriptors) {
                ASSERT(desc.count == 1);
                if (desc.is_pointer_window) {
                    // Unused windows are bound to a valid range but get a zero size, so the
                    // shader never accesses them
                    const GlobalMemoryWindow& window{pointer_windows[desc.cbuf_offset]};
                    const bool is_used{window.size != 0};
                    const GlobalMemoryWindow& bound{is_used ? window : pointer_windows[0]};
                    const auto [base, size] = buffer_cache.BindGraphicsStorageBufferRange(
                        stage, ssbo_index, bound.gpu_addr, (std::max<u32>)(bound.size, 0x100),
                        desc.is_written && is_used);
                    u32* const words{&pointer_window_words[desc.cbuf_offset *
                                                           NUM_POINTER_WINDOW_WORDS]};
                    words[0] = static_cast<u32>(base);
                    words[1] = static_cast<u32>(base >> 32);
                    words[2] = is_used ? size : 0;
                    ++ssbo_index;
                    continue;
                }
                buffer_cache.BindGraphicsStorageBuffer(stage, ssbo_index, desc.cbuf_index,
                                                       desc.cbuf_offset, desc.is_written);
                ++ssbo_index;
            }
        }
        const auto& cbufs{maxwell3d->state.shader_stages[stage].const_buffers};
        const auto read_handle{[&](const auto& desc, u32 index) {
            if (desc.cbuf_index == Shader::ATTRIBUTE_HANDLE_CBUF_INDEX) {
                return TexturePair(attribute_handle, via_header_index);
            }
            ASSERT(cbufs[desc.cbuf_index].enabled);
            const u32 index_offset{index << desc.size_shift};
            u32 offset{desc.cbuf_offset + index_offset};
            if constexpr (std::is_same_v<decltype(desc), const Shader::TextureDescriptor&>) {
                if (desc.has_index_cbuf) {
                    ASSERT(cbufs[desc.index_cbuf_index].enabled);
                    offset += gpu_memory->Read<u32>(cbufs[desc.index_cbuf_index].address +
                                                    desc.index_cbuf_offset)
                              << desc.index_shift;
                }
            }
            const GPUVAddr addr{cbufs[desc.cbuf_index].address + offset};
            if constexpr (std::is_same_v<decltype(desc), const Shader::TextureDescriptor&> ||
                          std::is_same_v<decltype(desc), const Shader::TextureBufferDescriptor&>) {
                if (desc.has_secondary) {
                    ASSERT(cbufs[desc.secondary_cbuf_index].enabled);
                    const u32 second_offset{desc.secondary_cbuf_offset};
                    const GPUVAddr separate_addr{cbufs[desc.secondary_cbuf_index].address +
                                                 second_offset};
                    const u32 lhs_raw{(gpu_memory->Read<u32>(addr) << desc.shift_left) & desc.mask};
                    const u32 rhs_raw{(gpu_memory->Read<u32>(separate_addr)
                                       << desc.secondary_shift_left) &
                                      desc.secondary_mask};
                    const u32 raw{lhs_raw | rhs_raw};
                    return TexturePair(raw, via_header_index);
                }
            }
            u32 raw{gpu_memory->Read<u32>(addr)};
            if constexpr (std::is_same_v<decltype(desc), const Shader::TextureDescriptor&> ||
                          std::is_same_v<decltype(desc), const Shader::TextureBufferDescriptor&>) {
                raw &= desc.mask;
            }
            return TexturePair(raw, via_header_index);
        }};
        const auto add_image{[&](const auto& desc, bool blacklist) LAMBDA_FORCEINLINE {
            for (u32 index = 0; index < desc.count; ++index) {
                const auto handle{read_handle(desc, index)};
                views.push_back({
                    .index = handle.first,
                    .blacklist = blacklist,
                    .id = {}
                });
            }
        }};
        if constexpr (Spec::has_texture_buffers) {
            for (const auto& desc : info.texture_buffer_descriptors) {
                add_image(desc, false);
            }
        }
        if constexpr (Spec::has_image_buffers) {
            for (const auto& desc : info.image_buffer_descriptors) {
                add_image(desc, false);
            }
        }
        for (const auto& desc : info.texture_descriptors) {
            for (u32 index = 0; index < desc.count; ++index) {
                const auto handle{read_handle(desc, index)};
                views.push_back({handle.first});

                VideoCommon::SamplerId sampler{texture_cache.GetSamplerId(handle.second, false)};
                samplers.push_back(sampler);
            }
        }
        if constexpr (Spec::has_images) {
            for (const auto& desc : info.image_descriptors) {
                add_image(desc, desc.is_written);
            }
        }

        return true;
    }};
    if constexpr (Spec::enabled_stages[0]) {
        config_stage(0);
    }
    if constexpr (Spec::enabled_stages[1]) {
        config_stage(1);
    }
    if constexpr (Spec::enabled_stages[2]) {
        config_stage(2);
    }
    if constexpr (Spec::enabled_stages[3]) {
        config_stage(3);
    }
    if constexpr (Spec::enabled_stages[4]) {
        config_stage(4);
    }
    ASSERT(views.size() == num_image_elements);
    ASSERT(samplers.size() == num_textures);
    texture_cache.FillImageViews(std::span(views.data(), views.size()), false, Spec::has_images);

    VideoCommon::ImageViewInOut* texture_buffer_it{views.data()};
    const auto bind_stage_info{[&](size_t stage) LAMBDA_FORCEINLINE {
        size_t index{};
        const auto add_buffer{[&](const auto& desc) {
            constexpr bool is_image = std::is_same_v<decltype(desc), const ImageBufferDescriptor&>;
            for (u32 i = 0; i < desc.count; ++i) {
                bool is_written{false};
                if constexpr (is_image) {
                    is_written = desc.is_written;
                }
                ImageView& image_view{texture_cache.GetImageView(texture_buffer_it->id)};
                PixelFormat format{image_view.format};
                if constexpr (is_image) {
                    if (const auto explicit_format{PixelFormatFromImageFormat(desc.format)}) {
                        format = *explicit_format;
                    }
                }
                buffer_cache.BindGraphicsTextureBuffer(stage, index, image_view.GpuAddr(),
                                                       image_view.BufferSize(), format,
                                                       is_written, is_image);
                ++index;
                ++texture_buffer_it;
            }
        }};
        buffer_cache.UnbindGraphicsTextureBuffers(stage);

        const Shader::Info& info{stage_infos[stage]};
        if constexpr (Spec::has_texture_buffers) {
            for (const auto& desc : info.texture_buffer_descriptors) {
                add_buffer(desc);
            }
        }
        if constexpr (Spec::has_image_buffers) {
            for (const auto& desc : info.image_buffer_descriptors) {
                add_buffer(desc);
            }
        }
        texture_buffer_it += Shader::NumDescriptors(info.texture_descriptors);
        if constexpr (Spec::has_images) {
            texture_buffer_it += Shader::NumDescriptors(info.image_descriptors);
        }
    }};
    if constexpr (Spec::enabled_stages[0]) {
        bind_stage_info(0);
    }
    if constexpr (Spec::enabled_stages[1]) {
        bind_stage_info(1);
    }
    if constexpr (Spec::enabled_stages[2]) {
        bind_stage_info(2);
    }
    if constexpr (Spec::enabled_stages[3]) {
        bind_stage_info(3);
    }
    if constexpr (Spec::enabled_stages[4]) {
        bind_stage_info(4);
    }

    if (regs.transform_feedback_enabled != 0) {
        scheduler.RequestOutsideRenderPassOperationContext();
    }

    buffer_cache.UpdateGraphicsBuffers(is_indexed);
    buffer_cache.BindHostGeometryBuffers(is_indexed);

    guest_descriptor_queue.Acquire(scheduler, num_descriptor_entries, uses_descriptor_buffer);
    buffer_cache.runtime.BeginStorageBufferBindings();

    RescalingPushConstant rescaling;
    RenderAreaPushConstant render_area;
    const VideoCommon::SamplerId* samplers_it{samplers.data()};
    const VideoCommon::ImageViewInOut* views_it{views.data()};
    const auto prepare_stage{[&](size_t stage) LAMBDA_FORCEINLINE {
        buffer_cache.BindHostStageBuffers(stage);
        PushImageDescriptors(texture_cache, guest_descriptor_queue, stage_infos[stage], rescaling,
                             samplers_it, views_it);
        const auto& info{stage_infos[stage]};
        if (info.uses_render_area) {
            render_area.uses_render_area = true;
            render_area.words = {static_cast<float>(regs.surface_clip.width),
                                 static_cast<float>(regs.surface_clip.height)};
        }
    }};
    if constexpr (Spec::enabled_stages[0]) {
        prepare_stage(0);
    }
    if constexpr (Spec::enabled_stages[1]) {
        prepare_stage(1);
    }
    if constexpr (Spec::enabled_stages[2]) {
        prepare_stage(2);
    }
    if constexpr (Spec::enabled_stages[3]) {
        prepare_stage(3);
    }
    if constexpr (Spec::enabled_stages[4]) {
        prepare_stage(4);
    }
    if (buffer_cache.any_buffer_uploaded) {
        buffer_cache.runtime.PostCopyBarrier();
        buffer_cache.any_buffer_uploaded = false;
    }
    texture_cache.UpdateRenderTargets(false);
    texture_cache.CheckFeedbackLoop(std::span<const VideoCommon::ImageViewInOut>{views.data(),
                                                                                 views.size()});
    const std::span<const VideoCommon::ImageViewInOut> view_span{views.data(), views.size()};
    if (scheduler.FrameSkip().Tracking() && TrackFrameSkip(view_span)) {
        return false;
    }
    if (scheduler.HasPendingFragmentBarrier()) {
        const bool depends_on_prior_work =
            has_side_effects || reads_storage || texture_cache.SamplesRenderTarget(view_span);
        if (scheduler.FragmentBarrierDependsOnPass(depends_on_prior_work) &&
            CanBarrierInRenderPass(view_span)) {
            scheduler.FragmentBarrierInRenderPass();
        } else {
            scheduler.ResolveFragmentBarrier(depends_on_prior_work);
        }
    }
    if (IsBuilt() && !pipeline) {
        return false;
    }
    const bool configured = ConfigureDraw(rescaling, render_area);
    // Vertex and fragment shaders, as named by shader dumps
    scheduler.NoteGpuWork('g', key.unique_hashes[1], key.unique_hashes[5]);
    if (scheduler.RenderCache().Tracking()) {
        TrackRenderCache(view_span, std::span(samplers.data(), samplers.size()), is_indexed,
                         configured);
    }
    // Transform feedback writes buffers that later draws of the same pass may read
    if (has_side_effects || regs.transform_feedback_enabled != 0) {
        scheduler.MarkRenderPassSideEffects();
    }
    if (writes_buffers || regs.transform_feedback_enabled != 0) {
        scheduler.MarkRenderPassBufferWrites();
    } else if (has_side_effects) {
        MarkRenderPassStorageImages(view_span);
    }
    return configured;
}

bool GraphicsPipeline::IsDeviceContiguous(GPUVAddr begin, GPUVAddr end) const {
    const std::optional<DAddr> base{gpu_memory->GpuToCpuAddress(begin)};
    if (!base) {
        return false;
    }
    for (GPUVAddr page = Common::AlignDown(begin, Core::DEVICE_PAGESIZE) + Core::DEVICE_PAGESIZE;
         page < end; page += Core::DEVICE_PAGESIZE) {
        const std::optional<DAddr> device_addr{gpu_memory->GpuToCpuAddress(page)};
        if (!device_addr || *device_addr != *base + (page - begin)) {
            return false;
        }
    }
    return true;
}

auto GraphicsPipeline::ComputePointerWindows()
    -> std::array<GlobalMemoryWindow, Shader::NUM_POINTER_WINDOWS> {
    // Bytes assumed to be reachable past each pointer (e.g. the fields of a struct)
    static constexpr u64 ACCESS_SIZE = 0x100;
    static constexpr u64 MAX_WINDOW_SIZE = 4ULL << 20;
    static constexpr u32 MAX_TABLE_SIZE = 0x10000;

    boost::container::small_vector<GPUVAddr, 64> pointers;
    GPUVAddr first_table{};
    for (size_t stage = 0; stage < NUM_STAGES; ++stage) {
        const auto& cbufs{maxwell3d->state.shader_stages[stage].const_buffers};
        for (const auto& table_desc : stage_infos[stage].pointer_table_descriptors) {
            const auto& cbuf{cbufs[table_desc.cbuf_index]};
            if (!cbuf.enabled) {
                continue;
            }
            const GPUVAddr descriptor_addr{cbuf.address + table_desc.cbuf_offset};
            const GPUVAddr table_addr{gpu_memory->Read<u64>(descriptor_addr)};
            const u32 table_size{
                (std::min)(gpu_memory->Read<u32>(descriptor_addr + 8), MAX_TABLE_SIZE)};
            const size_t num_entries{table_size / sizeof(u64)};
            if (table_addr == 0 || num_entries == 0) {
                continue;
            }
            if (first_table == 0) {
                first_table = table_addr;
            }
            pointer_table_scratch.resize(num_entries);
            gpu_memory->ReadBlockUnsafe(table_addr, pointer_table_scratch.data(),
                                        num_entries * sizeof(u64));
            for (const u64 pointer : pointer_table_scratch) {
                // GPU virtual addresses are 40 bits wide
                if (pointer != 0 && (pointer >> 40) == 0 &&
                    gpu_memory->GpuToCpuAddress(pointer)) {
                    pointers.push_back(pointer);
                }
            }
        }
    }
    std::ranges::sort(pointers);
    const auto [first, last] = std::ranges::unique(pointers);
    pointers.erase(first, last);

    // Group the pointed-to memory into as few windows as possible. Prefer tight windows and
    // only bridge larger gaps when the pointers do not fit otherwise.
    static constexpr std::array<u64, 3> MAX_GAPS{0x10000, 1ULL << 20, MAX_WINDOW_SIZE};
    std::array<GlobalMemoryWindow, Shader::NUM_POINTER_WINDOWS> windows{};
    size_t num_windows{};
    bool fits{};
    for (const u64 max_gap : MAX_GAPS) {
        windows = {};
        num_windows = 0;
        fits = true;
        for (const GPUVAddr pointer : pointers) {
            const GPUVAddr access_end{pointer + ACCESS_SIZE};
            if (num_windows > 0) {
                GlobalMemoryWindow& window{windows[num_windows - 1]};
                const GPUVAddr window_end{window.gpu_addr + window.size};
                if (pointer <= window_end + max_gap &&
                    access_end - window.gpu_addr <= MAX_WINDOW_SIZE &&
                    IsDeviceContiguous(window_end - 1, access_end)) {
                    window.size =
                        static_cast<u32>((std::max)(window_end, access_end) - window.gpu_addr);
                    continue;
                }
            }
            if (num_windows == windows.size()) {
                fits = false;
                break;
            }
            GPUVAddr window_end{access_end};
            if (!IsDeviceContiguous(pointer, window_end)) {
                window_end = Common::AlignUp(pointer + 1, Core::DEVICE_PAGESIZE);
            }
            windows[num_windows++] = GlobalMemoryWindow{
                .gpu_addr = pointer,
                .size = static_cast<u32>(window_end - pointer),
            };
        }
        if (fits) {
            break;
        }
    }
    if (!fits) {
        static bool warned = false;
        if (!warned) {
            warned = true;
            LOG_WARNING(Render_Vulkan,
                        "Pointers do not fit in {} global memory windows, some writes are lost",
                        windows.size());
        }
    }
    if (num_windows == 0 && first_table != 0) {
        // Keep a valid range to bind unused windows to; they are disabled with a zero size
        windows[0] = GlobalMemoryWindow{.gpu_addr = first_table, .size = 0};
    }
    return windows;
}

VkExtent2D GraphicsPipeline::AttachmentlessRenderArea(const Framebuffer* framebuffer) const {
    // Only the surface clip bounds a pass without attachments, and games leave it at its maximum
    // for storage-only draws. Tilers walk every tile of the render area, so bound it by the viewport.
    const VkExtent2D area = framebuffer->RenderArea();
    if (framebuffer->NumImages() != 0 || !viewport_bounds_fragments) {
        return area;
    }
    const auto& regs = maxwell3d->regs;
    const auto topology = maxwell3d->draw_manager.draw_state.topology;
    using Topology = Maxwell::PrimitiveTopology;
    const bool is_triangle = topology == Topology::Triangles ||
                             topology == Topology::TriangleStrip ||
                             topology == Topology::TriangleFan || topology == Topology::Quads ||
                             topology == Topology::QuadStrip || topology == Topology::Polygon;
    const auto& viewport = regs.viewport_transform[0];
    if (!is_triangle || !regs.viewport_scale_offset_enabled ||
        viewport.swizzle.x != Maxwell::ViewportSwizzle::PositiveX ||
        (viewport.swizzle.y != Maxwell::ViewportSwizzle::PositiveY &&
         viewport.swizzle.y != Maxwell::ViewportSwizzle::NegativeY)) {
        return area;
    }
    const float scale =
        texture_cache.IsRescaling() ? Settings::values.resolution_info.up_factor : 1.0f;
    const auto bound = [scale](float translate, float half_extent, u32 limit) {
        const float end = (translate + std::abs(half_extent)) * scale + 1.0f;
        if (!(end < static_cast<float>(limit))) {
            return limit;
        }
        return (std::max)(1U, static_cast<u32>(std::ceil(end)));
    };
    return VkExtent2D{
        .width = bound(viewport.translate_x, viewport.scale_x, area.width),
        .height = bound(viewport.translate_y, viewport.scale_y, area.height),
    };
}

template <typename Func>
static void ForEachImageView(const std::array<Shader::Info, 5>& stage_infos,
                             std::span<const VideoCommon::ImageViewInOut> views, Func&& func) {
    // Views are laid out per stage as texture buffers, image buffers, textures and images
    size_t index = 0;
    for (const Shader::Info& info : stage_infos) {
        index += Shader::NumDescriptors(info.texture_buffer_descriptors);
        index += Shader::NumDescriptors(info.image_buffer_descriptors);
        for (const auto& desc : info.texture_descriptors) {
            for (u32 i = 0; i < desc.count && index < views.size(); ++i) {
                func(views[index++], false, false);
            }
        }
        for (const auto& desc : info.image_descriptors) {
            for (u32 i = 0; i < desc.count && index < views.size(); ++i) {
                func(views[index++], true, desc.is_written);
            }
        }
    }
}

bool GraphicsPipeline::CanBarrierInRenderPass(
    std::span<const VideoCommon::ImageViewInOut> views) const {
    // A barrier inside the pass only orders accesses to the same pixel. Storage-blended UI fits
    // that, while splitting the pass costs tilers a flush of every tile.
    if (!device.IsTiler() || !Settings::values.tile_fragment_barriers.GetValue() ||
        writes_buffers || pre_fragment_reads_storage || !scheduler.CanBarrierInRenderPass()) {
        return false;
    }
    bool samples_written_image = false;
    ForEachImageView(stage_infos, views, [&](const VideoCommon::ImageViewInOut& view, bool is_image, bool) {
        if (is_image || !view.id || samples_written_image) {
            return;
        }
        const ImageView& image_view = texture_cache.GetImageView(view.id);
        samples_written_image = image_view.image_id &&
                                scheduler.RenderPassWritesStorageImage(image_view.ImageHandle());
    });
    return !samples_written_image;
}

bool GraphicsPipeline::TrackFrameSkip(std::span<const VideoCommon::ImageViewInOut> views) {
    SmartFrameSkip& frame_skip = scheduler.FrameSkip();
    const auto& regs = maxwell3d->regs;
    boost::container::small_vector<VkImage, 16> outputs;
    size_t view_index = 0;
    for (const Shader::Info& info : stage_infos) {
        view_index += Shader::NumDescriptors(info.texture_buffer_descriptors);
        view_index += Shader::NumDescriptors(info.image_buffer_descriptors);
        const auto note = [&](bool is_read, bool is_written) {
            if (view_index >= views.size()) {
                return;
            }
            const VideoCommon::ImageViewInOut& view = views[view_index++];
            if (!view.id) {
                return;
            }
            const ImageView& image_view = texture_cache.GetImageView(view.id);
            if (!image_view.image_id) {
                return;
            }
            const VkImage image = image_view.ImageHandle();
            if (is_read) {
                frame_skip.NoteRead(image);
            }
            if (is_written) {
                frame_skip.NoteWrite(image, true);
                outputs.push_back(image);
            }
        };
        for (const auto& desc : info.texture_descriptors) {
            for (u32 i = 0; i < desc.count; ++i) {
                note(true, false);
            }
        }
        for (const auto& desc : info.image_descriptors) {
            for (u32 i = 0; i < desc.count; ++i) {
                note(desc.is_read || !desc.is_written, desc.is_written);
            }
        }
    }

    const Framebuffer* const framebuffer = texture_cache.GetFramebuffer();
    const auto& images = framebuffer->Images();
    const auto& formats = framebuffer->RenderPassKeyBase().color_formats;
    u32 image_index = 0;
    for (size_t rt = 0; rt < Maxwell::NumRenderTargets; ++rt) {
        if (formats[rt] == VideoCore::Surface::PixelFormat::Invalid) {
            continue;
        }
        const VkImage image = images[image_index++];
        const auto& mask = regs.color_mask[regs.color_mask_common ? 0 : rt];
        if (!mask.R && !mask.G && !mask.B && !mask.A) {
            continue;
        }
        const bool overwrite =
            mask.R && mask.G && mask.B && mask.A && regs.blend.enable[rt] == 0;
        frame_skip.NoteWrite(image, overwrite);
        outputs.push_back(image);
    }
    if (image_index < framebuffer->NumImages()) {
        const VkImage image = images[framebuffer->NumImages() - 1];
        const bool depth_reads =
            regs.depth_test_enable != 0 &&
            regs.depth_test_func != Maxwell::ComparisonOp::Always_D3D &&
            regs.depth_test_func != Maxwell::ComparisonOp::Always_GL;
        const bool stencil = regs.stencil_enable != 0;
        if (depth_reads || stencil) {
            frame_skip.NoteRead(image);
        }
        if (regs.depth_write_enabled != 0 || stencil) {
            frame_skip.NoteWrite(image, true);
            outputs.push_back(image);
        }
    }

    if (!frame_skip.Skipping() || outputs.empty() || writes_buffers ||
        regs.transform_feedback_enabled != 0 || !frame_skip.AllDiscardable(outputs)) {
        return false;
    }
    frame_skip.NoteSkippedDraw();
    return true;
}

void GraphicsPipeline::TrackRenderCache(std::span<const VideoCommon::ImageViewInOut> views,
                                        std::span<const VideoCommon::SamplerId> samplers,
                                        bool is_indexed, bool configured) {
    const auto mix = [](u64 hash, u64 value) { return SmartCache::Mix(hash, value); };
    SmartCache& cache = scheduler.RenderCache();
    const auto& regs = maxwell3d->regs;
    const bool hashing = cache.Hashing();
    const bool hashable = configured && !writes_buffers && !has_side_effects &&
                          !uses_pointer_windows && regs.transform_feedback_enabled == 0 &&
                          (regs.zpass_pixel_count_enable == 0 ||
                           !scheduler.FrameSkip().OcclusionQueriesInUse());
    u64 sig = 0;
    const auto mix_image = [&](const VideoCommon::ImageViewInOut& view, bool is_written) {
        if (!view.id) {
            sig = mix(sig, 0);
            return;
        }
        const ImageView& image_view = texture_cache.GetImageView(view.id);
        sig = mix(sig, view.id.index);
        sig = mix(sig, static_cast<u64>(image_view.format));
        if (!image_view.image_id) {
            sig = mix(sig, image_view.GpuAddr());
            return;
        }
        const VkImage image = image_view.ImageHandle();
        if (is_written) {
            cache.AddStorageOutput(image);
        } else if (hashing) {
            sig = mix(sig, cache.ContentOf(image));
        }
    };
    ForEachImageView(stage_infos, views,
                     [&](const VideoCommon::ImageViewInOut& view, bool is_image, bool is_written) {
                         mix_image(view, is_image && is_written);
                     });
    if (!hashing) {
        return;
    }
    if (!hashable) {
        cache.SetUnhashable();
        return;
    }

    thread_local std::vector<u8> scratch;
    const auto hash_range = [&](GPUVAddr addr, size_t size) -> u64 {
        if (addr == 0 || size == 0) {
            return 0;
        }
        size = (std::min<size_t>)(size, size_t{1} << 20);
        const u8* span = gpu_memory->GetSpan(addr, size);
        if (!span) {
            scratch.resize(size);
            gpu_memory->ReadBlockUnsafe(addr, scratch.data(), size);
            span = scratch.data();
        }
        return Common::CityHash64(reinterpret_cast<const char*>(span), size);
    };
    const auto hash_obj = [](const auto& obj) {
        return Common::CityHash64(reinterpret_cast<const char*>(&obj), sizeof(obj));
    };
    sig = mix(sig, key.Hash());
#define HASH_REG(name) sig = mix(sig, hash_obj(regs.name))
    HASH_REG(viewport_transform);
    HASH_REG(viewports);
    HASH_REG(scissor_test);
    HASH_REG(blend_color);
    HASH_REG(blend);
    HASH_REG(blend_per_target);
    HASH_REG(blend_per_target_enabled);
    HASH_REG(color_mask);
    HASH_REG(color_mask_common);
    HASH_REG(stencil_front_ref);
    HASH_REG(stencil_front_mask);
    HASH_REG(stencil_front_func_mask);
    HASH_REG(stencil_front_op);
    HASH_REG(stencil_back_ref);
    HASH_REG(stencil_back_mask);
    HASH_REG(stencil_back_func_mask);
    HASH_REG(stencil_back_op);
    HASH_REG(stencil_two_side_enable);
    HASH_REG(stencil_enable);
    HASH_REG(depth_test_enable);
    HASH_REG(depth_write_enabled);
    HASH_REG(depth_test_func);
    HASH_REG(depth_bias);
    HASH_REG(depth_bias_clamp);
    HASH_REG(slope_scale_depth_bias);
    HASH_REG(depth_bounds);
    HASH_REG(depth_bounds_enable);
    HASH_REG(depth_mode);
    HASH_REG(polygon_offset_point_enable);
    HASH_REG(polygon_offset_line_enable);
    HASH_REG(polygon_offset_fill_enable);
    HASH_REG(line_width_smooth);
    HASH_REG(line_width_aliased);
    HASH_REG(gl_cull_test_enabled);
    HASH_REG(gl_cull_face);
    HASH_REG(gl_front_face);
    HASH_REG(window_origin);
    HASH_REG(primitive_restart);
    HASH_REG(rasterize_enable);
    HASH_REG(logic_op);
    HASH_REG(vertex_attrib_format);
    HASH_REG(vertex_stream_instances);
    HASH_REG(rt_control);
    HASH_REG(surface_clip);
    HASH_REG(anti_alias_alpha_control);
    HASH_REG(conservative_raster_enable);
    HASH_REG(viewport_scale_offset_enabled);
    HASH_REG(line_stipple_enable);
    HASH_REG(point_size);
    HASH_REG(user_clip_enable);
    HASH_REG(polygon_mode_front);
    HASH_REG(polygon_mode_back);
    HASH_REG(alpha_test_enabled);
    HASH_REG(alpha_test_ref);
    HASH_REG(alpha_test_func);
    HASH_REG(viewport_clip_control);
#undef HASH_REG
    for (const VideoCommon::SamplerId sampler : samplers) {
        sig = mix(sig, sampler.index);
    }
    for (size_t stage = 0; stage < stage_infos.size(); ++stage) {
        const Shader::Info& info = stage_infos[stage];
        if (info.uses_global_memory || !info.storage_buffers_descriptors.empty() ||
            !info.texture_buffer_descriptors.empty() || !info.image_buffer_descriptors.empty()) {
            cache.SetUnhashable();
            return;
        }
        u32 mask = info.constant_buffer_mask;
        const auto& cbufs = maxwell3d->state.shader_stages[stage].const_buffers;
        while (mask != 0) {
            const u32 index = static_cast<u32>(std::countr_zero(mask));
            mask &= mask - 1;
            const auto& cbuf = cbufs[index];
            if (!cbuf.enabled) {
                continue;
            }
            u32 size = info.constant_buffer_used_sizes[index];
            if (size == 0 || size > cbuf.size) {
                size = cbuf.size;
            }
            sig = mix(sig, mix(index, hash_range(cbuf.address, size)));
        }
    }
    for (size_t i = 0; i < regs.vertex_streams.size(); ++i) {
        const auto& stream = regs.vertex_streams[i];
        if (!stream.IsEnabled()) {
            continue;
        }
        const GPUVAddr start = stream.Address();
        const GPUVAddr end = regs.vertex_stream_limits[i].Address();
        sig = mix(sig, stream.stride);
        if (end >= start) {
            sig = mix(sig, hash_range(start, end - start + 1));
        }
    }
    if (is_indexed) {
        const auto& index_buffer = maxwell3d->draw_manager.draw_state.index_buffer;
        sig = mix(sig, static_cast<u64>(index_buffer.format));
        sig = mix(sig, hash_range(index_buffer.IndexStart(),
                                       size_t{index_buffer.count} *
                                           index_buffer.FormatSizeInBytes()));
    }
    cache.AddDraw(sig);
}

void GraphicsPipeline::MarkRenderPassStorageImages(
    std::span<const VideoCommon::ImageViewInOut> views) {
    ForEachImageView(stage_infos, views,
                     [&](const VideoCommon::ImageViewInOut& view, bool is_image, bool is_written) {
                         if (!is_image || !is_written || !view.id) {
                             return;
                         }
                         const ImageView& image_view = texture_cache.GetImageView(view.id);
                         if (image_view.image_id) {
                             scheduler.MarkRenderPassStorageImage(image_view.ImageHandle());
                         }
                     });
}

bool GraphicsPipeline::ConfigureDraw(const RescalingPushConstant& rescaling,
                                     const RenderAreaPushConstant& render_area) {
    const void* const descriptor_data{guest_descriptor_queue.UpdateData()};

    VkDeviceSize descriptor_buffer_offset{};
    u32 descriptor_buffer_chunk{};
    if (descriptor_set_layout && uses_descriptor_buffer) {
        const auto* const entries = static_cast<const DescriptorUpdateEntry*>(descriptor_data);
        const bool reuse_allocation =
            last_descriptor_buffer_generation == descriptor_buffer_ring.CurrentGeneration() &&
            last_descriptor_payload.size() == num_descriptor_entries &&
            std::memcmp(last_descriptor_payload.data(), entries,
                        num_descriptor_entries * sizeof(DescriptorUpdateEntry)) == 0;
        if (reuse_allocation) {
            descriptor_buffer_offset = last_descriptor_buffer_offset;
            descriptor_buffer_chunk = last_descriptor_buffer_chunk;
            descriptor_buffer_ring.TouchFrame(scheduler);
        } else {
            const DescriptorBufferRing::Allocation alloc{
                descriptor_buffer_ring.Allocate(scheduler, descriptor_buffer_layout.size)};
            if (!alloc.host) {
                LOG_DEBUG(Render_Vulkan, "Failed to reserve descriptor memory, skipping draw");
                return false;
            }
            WriteDescriptorBuffer(device, descriptor_buffer_layout, entries, alloc.host);
            descriptor_buffer_offset = alloc.offset;
            descriptor_buffer_chunk = alloc.chunk;
            last_descriptor_buffer_offset = alloc.offset;
            last_descriptor_buffer_chunk = alloc.chunk;
            last_descriptor_buffer_generation = alloc.generation;
            last_descriptor_payload.assign(entries, entries + num_descriptor_entries);
        }
    }

    const VkDeviceAddress storage_buffer_table{buffer_cache.runtime.UploadStorageBufferAddresses(
        uses_large_storage, wants_large_storage)};
    VkDeviceAddress pointer_windows_table{};
    if (uses_pointer_windows) {
        const auto ref{buffer_cache.runtime.UploadStagingBuffer(sizeof(pointer_window_words))};
        std::memcpy(ref.mapped_span.data(), pointer_window_words.data(), sizeof(pointer_window_words));
        pointer_windows_table = ref.device_address + ref.offset;
    }
    const Framebuffer* const framebuffer = texture_cache.GetFramebuffer();
    scheduler.RequestRenderpass(framebuffer, AttachmentlessRenderArea(framebuffer));
    if (!is_built.load(std::memory_order::relaxed)) {
        // Wait for the pipeline to be built
        scheduler.Record([this](vk::CommandBuffer) {
            std::unique_lock lock{build_mutex};
            build_condvar.wait(lock, [this] { return is_built.load(std::memory_order::relaxed); });
        });
    }
    const bool is_rescaling{texture_cache.IsRescaling()};
    const bool update_rescaling{scheduler.UpdateRescaling(is_rescaling)};
    const bool bind_pipeline{scheduler.UpdateGraphicsPipeline(this)};
    const bool bind_descriptor_buffer{
        descriptor_set_layout && uses_descriptor_buffer &&
        scheduler.UpdateDescriptorBufferChunk(descriptor_buffer_chunk)};

    // Log graphics pipeline binding
    if (bind_pipeline && GPU::Logging::IsActive() &&
        Settings::values.gpu_log_vulkan_calls.GetValue()) {
        const std::string pipeline_info = std::format("hash={:#016x}", key.Hash());
        GPU::Logging::GPULogger::GetInstance().LogPipelineBind(false, pipeline_info);
    }

    bool update_descriptors = true;
    if (descriptor_set_layout && !uses_push_descriptor && !uses_descriptor_buffer) {
        const auto* const entries = static_cast<const DescriptorUpdateEntry*>(descriptor_data);
        update_descriptors =
            bind_pipeline || last_descriptor_payload.size() != num_descriptor_entries ||
            std::memcmp(last_descriptor_payload.data(), entries,
                        num_descriptor_entries * sizeof(DescriptorUpdateEntry)) != 0;
        if (update_descriptors) {
            last_descriptor_payload.assign(entries, entries + num_descriptor_entries);
        }
    }
    scheduler.Record([this, descriptor_data, bind_pipeline, update_descriptors,
                      storage_buffer_table, pointer_windows_table,
                      descriptor_buffer_offset, descriptor_buffer_chunk,
                      bind_descriptor_buffer, rescaling_data = rescaling.Data(), is_rescaling,
                      tiling_data = rescaling.TilingData(),
                      update_rescaling, uses_render_area = render_area.uses_render_area,
                      render_area_data = render_area.words,
                      uses_windows = uses_pointer_windows](vk::CommandBuffer cmdbuf) {
        if (bind_descriptor_buffer) {
            const VkDescriptorBufferBindingInfoEXT binding_info{
                descriptor_buffer_ring.BindingInfo(descriptor_buffer_chunk)};
            cmdbuf.BindDescriptorBuffersEXT(binding_info);
        }
        if (bind_pipeline) {
            if (!pipeline) {
                return;
            }
            cmdbuf.BindPipeline(VK_PIPELINE_BIND_POINT_GRAPHICS, *pipeline);
        }
        cmdbuf.PushConstants(*pipeline_layout, VK_SHADER_STAGE_ALL_GRAPHICS,
                             RESCALING_LAYOUT_WORDS_OFFSET, sizeof(rescaling_data),
                             rescaling_data.data());
        cmdbuf.PushConstants(*pipeline_layout, VK_SHADER_STAGE_ALL_GRAPHICS,
                             Shader::Backend::SPIRV::TEXTURE_TILING_OFFSET, sizeof(tiling_data),
                             tiling_data.data());
        cmdbuf.PushConstants(*pipeline_layout, VK_SHADER_STAGE_ALL_GRAPHICS,
                             Shader::Backend::SPIRV::STORAGE_BUFFER_TABLE_OFFSET,
                             sizeof(storage_buffer_table), &storage_buffer_table);
        if (uses_windows) {
            cmdbuf.PushConstants(*pipeline_layout, VK_SHADER_STAGE_ALL_GRAPHICS,
                                 Shader::Backend::SPIRV::POINTER_WINDOWS_TABLE_OFFSET,
                                 sizeof(pointer_windows_table), &pointer_windows_table);
        }
        if (update_rescaling) {
            const f32 config_down_factor{Settings::values.resolution_info.down_factor};
            const f32 scale_down_factor{is_rescaling ? config_down_factor : 1.0f};
            cmdbuf.PushConstants(*pipeline_layout, VK_SHADER_STAGE_ALL_GRAPHICS,
                                 RESCALING_LAYOUT_DOWN_FACTOR_OFFSET, sizeof(scale_down_factor),
                                 &scale_down_factor);
        }
        if (uses_render_area) {
            cmdbuf.PushConstants(*pipeline_layout, VK_SHADER_STAGE_ALL_GRAPHICS,
                                 RENDERAREA_LAYOUT_OFFSET, sizeof(render_area_data),
                                 &render_area_data);
        }
        if (!descriptor_set_layout) {
            return;
        }
        if (uses_descriptor_buffer) {
            const u32 buffer_index{};
            cmdbuf.SetDescriptorBufferOffsetsEXT(VK_PIPELINE_BIND_POINT_GRAPHICS, *pipeline_layout,
                                                 0, buffer_index, descriptor_buffer_offset);
        } else if (uses_push_descriptor) {
            cmdbuf.PushDescriptorSetWithTemplateKHR(*descriptor_update_template, *pipeline_layout,
                                                    0, descriptor_data);
        } else if (update_descriptors) {
            const VkDescriptorSet descriptor_set{descriptor_allocator.Commit()};
            const vk::Device& dev{device.GetLogical()};
            dev.UpdateDescriptorSet(descriptor_set, *descriptor_update_template, descriptor_data);
            cmdbuf.BindDescriptorSets(VK_PIPELINE_BIND_POINT_GRAPHICS, *pipeline_layout, 0,
                                      descriptor_set, nullptr);
        }
    });
    return true;
}

void GraphicsPipeline::MakePipeline(VkRenderPass render_pass) {
    FixedPipelineState::DynamicState dynamic{};
    if (!key.state.extended_dynamic_state) {
        dynamic = key.state.dynamic_state;
    } else {
        dynamic.raw1 = key.state.dynamic_state.raw1;
    }
    static_vector<VkVertexInputBindingDescription, 32> vertex_bindings;
    static_vector<VkVertexInputBindingDivisorDescriptionEXT, 32> vertex_binding_divisors;
    static_vector<VkVertexInputAttributeDescription, 32> vertex_attributes;
    if (!key.state.dynamic_vertex_input) {
        const size_t num_vertex_arrays = (std::min)(
            Maxwell::NumVertexArrays, static_cast<size_t>(device.GetMaxVertexInputBindings()));
        for (size_t index = 0; index < num_vertex_arrays; ++index) {
            const bool instanced = key.state.binding_divisors[index] != 0;
            const auto rate =
                instanced ? VK_VERTEX_INPUT_RATE_INSTANCE : VK_VERTEX_INPUT_RATE_VERTEX;
            vertex_bindings.push_back({
                .binding = static_cast<u32>(index),
                .stride = key.state.vertex_strides[index],
                .inputRate = rate,
            });
            if (instanced) {
                vertex_binding_divisors.push_back({
                    .binding = static_cast<u32>(index),
                    .divisor = key.state.binding_divisors[index],
                });
            }
        }
        for (size_t index = 0; index < key.state.attributes.size(); ++index) {
            const auto& attribute = key.state.attributes[index];
            if (!attribute.enabled || !stage_infos[0].loads.Generic(index)) {
                continue;
            }
            vertex_attributes.push_back({
                .location = static_cast<u32>(index),
                .binding = attribute.buffer,
                .format = MaxwellToVK::VertexFormat(device, attribute.Type(), attribute.Size()),
                .offset = attribute.offset,
            });
        }
    }
    ASSERT(vertex_attributes.size() <= device.GetMaxVertexInputAttributes());

    VkPipelineVertexInputStateCreateInfo vertex_input_ci{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
        .pNext = nullptr,
        .flags = 0,
        .vertexBindingDescriptionCount = static_cast<u32>(vertex_bindings.size()),
        .pVertexBindingDescriptions = vertex_bindings.data(),
        .vertexAttributeDescriptionCount = static_cast<u32>(vertex_attributes.size()),
        .pVertexAttributeDescriptions = vertex_attributes.data(),
    };
    const VkPipelineVertexInputDivisorStateCreateInfoEXT input_divisor_ci{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_DIVISOR_STATE_CREATE_INFO_EXT,
        .pNext = nullptr,
        .vertexBindingDivisorCount = static_cast<u32>(vertex_binding_divisors.size()),
        .pVertexBindingDivisors = vertex_binding_divisors.data(),
    };
    if (!vertex_binding_divisors.empty()) {
        vertex_input_ci.pNext = &input_divisor_ci;
    }
    const bool has_tess_stages = spv_modules[1] || spv_modules[2];
    auto input_assembly_topology = MaxwellToVK::PrimitiveTopology(device, key.state.topology);
    if (input_assembly_topology == VK_PRIMITIVE_TOPOLOGY_PATCH_LIST) {
        if (!has_tess_stages) {
            LOG_WARNING(Render_Vulkan, "Patch topology used without tessellation, using points");
            input_assembly_topology = VK_PRIMITIVE_TOPOLOGY_POINT_LIST;
        }
    } else {
        if (has_tess_stages) {
            // The Vulkan spec requires patch list IA topology be used with tessellation
            // shader stages. Forcing it fixes a crash on some drivers
            LOG_WARNING(Render_Vulkan,
                        "Patch topology not used with tessellation, using patch list");
            input_assembly_topology = VK_PRIMITIVE_TOPOLOGY_PATCH_LIST;
        }
    }
    const VkPipelineInputAssemblyStateCreateInfo input_assembly_ci{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
        .pNext = nullptr,
        .flags = 0,
        .topology = input_assembly_topology,
        .primitiveRestartEnable =
        // MoltenVK/Metal always has primitive restart enabled and cannot disable it
        device.IsMoltenVK() ? VK_TRUE :
        (dynamic.primitive_restart_enable != 0 &&
                ((input_assembly_topology != VK_PRIMITIVE_TOPOLOGY_PATCH_LIST &&
                  device.IsTopologyListPrimitiveRestartSupported()) ||
                 SupportsPrimitiveRestart(input_assembly_topology) ||
                 (input_assembly_topology == VK_PRIMITIVE_TOPOLOGY_PATCH_LIST &&
                  device.IsPatchListPrimitiveRestartSupported()))
            ? VK_TRUE
            : VK_FALSE),
    };
    const VkPipelineTessellationStateCreateInfo tessellation_ci{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_TESSELLATION_STATE_CREATE_INFO,
        .pNext = nullptr,
        .flags = 0,
        .patchControlPoints = key.state.patch_control_points_minus_one.Value() + 1,
    };
    std::array<VkViewportSwizzleNV, Maxwell::NumViewports> swizzles;
    std::ranges::transform(key.state.viewport_swizzles, swizzles.begin(), UnpackViewportSwizzle);
    VkPipelineViewportSwizzleStateCreateInfoNV swizzle_ci{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_SWIZZLE_STATE_CREATE_INFO_NV,
        .pNext = nullptr,
        .flags = 0,
        .viewportCount = Maxwell::NumViewports,
        .pViewportSwizzles = swizzles.data(),
    };
    VkPipelineViewportDepthClipControlCreateInfoEXT ndc_info{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_DEPTH_CLIP_CONTROL_CREATE_INFO_EXT,
        .pNext = nullptr,
        .negativeOneToOne = key.state.ndc_minus_one_to_one.Value() != 0 ? VK_TRUE : VK_FALSE,
    };
    const u32 num_viewports = std::min<u32>(device.GetMaxViewports(), Maxwell::NumViewports);
    VkPipelineViewportStateCreateInfo viewport_ci{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
        .pNext = nullptr,
        .flags = 0,
        .viewportCount = num_viewports,
        .pViewports = nullptr,
        .scissorCount = num_viewports,
        .pScissors = nullptr,
    };
    if (device.IsNvViewportSwizzleSupported()) {
        swizzle_ci.pNext = std::exchange(viewport_ci.pNext, &swizzle_ci);
    }
    if (device.IsExtDepthClipControlSupported()) {
        ndc_info.pNext = std::exchange(viewport_ci.pNext, &ndc_info);
    }
    VkPipelineRasterizationStateCreateInfo rasterization_ci{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
        .pNext = nullptr,
        .flags = 0,
        .depthClampEnable =
        static_cast<VkBool32>(dynamic.depth_clamp_disabled == 0 ? VK_TRUE : VK_FALSE),
        .rasterizerDiscardEnable =
        static_cast<VkBool32>(dynamic.rasterize_enable == 0 ? VK_TRUE : VK_FALSE),
        .polygonMode =
        MaxwellToVK::PolygonMode(FixedPipelineState::UnpackPolygonMode(key.state.polygon_mode)),
        .cullMode = static_cast<VkCullModeFlags>(
            dynamic.cull_enable ? MaxwellToVK::CullFace(dynamic.CullFace()) : VK_CULL_MODE_NONE),
        .frontFace = MaxwellToVK::FrontFace(dynamic.FrontFace()),
        .depthBiasEnable = (dynamic.depth_bias_enable != 0 ? VK_TRUE : VK_FALSE),
        .depthBiasConstantFactor = 0.0f,
        .depthBiasClamp = 0.0f,
        .depthBiasSlopeFactor = 0.0f,
        .lineWidth = 1.0f,
        // TODO(alekpop): Transfer from regs
    };
    const bool smooth_lines_supported =
        device.IsExtLineRasterizationSupported() && device.SupportsSmoothLines();
    const bool stippled_lines_supported =
        device.IsExtLineRasterizationSupported() && device.SupportsStippledRectangularLines();
    VkPipelineRasterizationLineStateCreateInfoEXT line_state{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_LINE_STATE_CREATE_INFO_EXT,
        .pNext = nullptr,
        .lineRasterizationMode = key.state.smooth_lines != 0 && smooth_lines_supported
                                     ? VK_LINE_RASTERIZATION_MODE_RECTANGULAR_SMOOTH_EXT
                                     : VK_LINE_RASTERIZATION_MODE_RECTANGULAR_EXT,
        .stippledLineEnable =
            (dynamic.line_stipple_enable && stippled_lines_supported) ? VK_TRUE : VK_FALSE,
        .lineStippleFactor = key.state.line_stipple_factor,
        .lineStipplePattern = static_cast<uint16_t>(key.state.line_stipple_pattern),
    };
    VkPipelineRasterizationConservativeStateCreateInfoEXT conservative_raster{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_CONSERVATIVE_STATE_CREATE_INFO_EXT,
        .pNext = nullptr,
        .flags = 0,
        .conservativeRasterizationMode = key.state.conservative_raster_enable != 0
                                             ? VK_CONSERVATIVE_RASTERIZATION_MODE_OVERESTIMATE_EXT
                                             : VK_CONSERVATIVE_RASTERIZATION_MODE_DISABLED_EXT,
        .extraPrimitiveOverestimationSize = 0.0f,
    };
    const bool supports_provoking_first_mode = device.SupportsProvokingVertexFirstMode();
    const bool supports_provoking_last_mode = device.SupportsProvokingVertexLastMode();
    const bool requested_provoking_last_mode = key.state.provoking_vertex_last != 0;
    const VkProvokingVertexModeEXT provoking_vertex_mode =
        requested_provoking_last_mode
            ? (supports_provoking_last_mode ? VK_PROVOKING_VERTEX_MODE_LAST_VERTEX_EXT
                                            : VK_PROVOKING_VERTEX_MODE_FIRST_VERTEX_EXT)
            : (supports_provoking_first_mode ? VK_PROVOKING_VERTEX_MODE_FIRST_VERTEX_EXT
                                             : VK_PROVOKING_VERTEX_MODE_LAST_VERTEX_EXT);
    VkPipelineRasterizationProvokingVertexStateCreateInfoEXT provoking_vertex{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_PROVOKING_VERTEX_STATE_CREATE_INFO_EXT,
        .pNext = nullptr,
        .provokingVertexMode = provoking_vertex_mode,
    };

    if (IsLine(input_assembly_topology) && device.IsExtLineRasterizationSupported()) {
        line_state.pNext = std::exchange(rasterization_ci.pNext, &line_state);
    }
    if (device.IsExtConservativeRasterizationSupported()) {
        conservative_raster.pNext = std::exchange(rasterization_ci.pNext, &conservative_raster);
    }
    if (device.IsExtProvokingVertexSupported()) {
        provoking_vertex.pNext = std::exchange(rasterization_ci.pNext, &provoking_vertex);
    }
    VkPipelineRasterizationDepthClipStateCreateInfoEXT depth_clip{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_DEPTH_CLIP_STATE_CREATE_INFO_EXT,
        .pNext = nullptr,
        .flags = 0,
        .depthClipEnable =
            static_cast<VkBool32>(dynamic.depth_clip_disabled == 0 ? VK_TRUE : VK_FALSE),
    };
    if (device.IsExtDepthClipEnableSupported()) {
        depth_clip.pNext = std::exchange(rasterization_ci.pNext, &depth_clip);
    }

    const bool supports_alpha_output = fragment_has_color0_output;
    const bool alpha_to_one_supported = device.SupportsAlphaToOne();
    const VkPipelineMultisampleStateCreateInfo multisample_ci{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
        .pNext = nullptr,
        .flags = 0,
        .rasterizationSamples = MaxwellToVK::MsaaMode(key.state.msaa_mode),
        .sampleShadingEnable = Settings::values.sample_shading.GetValue() > 0 ? VK_TRUE : VK_FALSE,
        .minSampleShading = f32(Settings::values.sample_shading.GetValue()) / 100.0f,
        .pSampleMask = nullptr,
        .alphaToCoverageEnable =
            supports_alpha_output && key.state.alpha_to_coverage_enabled != 0 ? VK_TRUE : VK_FALSE,
        .alphaToOneEnable = supports_alpha_output && alpha_to_one_supported &&
                           key.state.alpha_to_one_enabled != 0 ? VK_TRUE : VK_FALSE,
    };
    const VkPipelineDepthStencilStateCreateInfo depth_stencil_ci{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO,
        .pNext = nullptr,
        .flags = 0,
        .depthTestEnable = dynamic.depth_test_enable,
        .depthWriteEnable = dynamic.depth_write_enable,
        .depthCompareOp = dynamic.depth_test_enable
                              ? MaxwellToVK::ComparisonOp(dynamic.DepthTestFunc())
                              : VK_COMPARE_OP_ALWAYS,
        .depthBoundsTestEnable = dynamic.depth_bounds_enable && device.IsDepthBoundsSupported(),
        .stencilTestEnable = dynamic.stencil_enable,
        .front = GetStencilFaceState(dynamic.front),
        .back = GetStencilFaceState(dynamic.back),
        .minDepthBounds = f32(key.state.depth_bounds_min),
        .maxDepthBounds = f32(key.state.depth_bounds_max),
    };
    if (dynamic.depth_bounds_enable && !device.IsDepthBoundsSupported()) {
        LOG_WARNING(Render_Vulkan, "Depth bounds is enabled but not supported");
    }
    static_vector<VkPipelineColorBlendAttachmentState, Maxwell::NumRenderTargets> cb_attachments;
    const size_t num_attachments{NumAttachments(key.state)};
    for (size_t index = 0; index < num_attachments; ++index) {
        static constexpr std::array mask_table{
            VK_COLOR_COMPONENT_R_BIT,
            VK_COLOR_COMPONENT_G_BIT,
            VK_COLOR_COMPONENT_B_BIT,
            VK_COLOR_COMPONENT_A_BIT,
        };
        const auto& blend{key.state.attachments[index]};
        const std::array mask{blend.Mask()};
        VkColorComponentFlags write_mask{};
        for (size_t i = 0; i < mask_table.size(); ++i) {
            write_mask |= mask[i] ? mask_table[i] : 0;
        }
        cb_attachments.push_back({
            .blendEnable = blend.enable != 0,
            .srcColorBlendFactor = MaxwellToVK::BlendFactor(blend.SourceRGBFactor()),
            .dstColorBlendFactor = MaxwellToVK::BlendFactor(blend.DestRGBFactor()),
            .colorBlendOp = MaxwellToVK::BlendEquation(blend.EquationRGB()),
            .srcAlphaBlendFactor = MaxwellToVK::BlendFactor(blend.SourceAlphaFactor()),
            .dstAlphaBlendFactor = MaxwellToVK::BlendFactor(blend.DestAlphaFactor()),
            .alphaBlendOp = MaxwellToVK::BlendEquation(blend.EquationAlpha()),
            .colorWriteMask = write_mask,
        });
    }
    const VkPipelineColorBlendStateCreateInfo color_blend_ci{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
        .pNext = nullptr,
        .flags = 0,
        .logicOpEnable = dynamic.logic_op_enable != 0,
        .logicOp = static_cast<VkLogicOp>(dynamic.logic_op.Value()),
        .attachmentCount = static_cast<u32>(cb_attachments.size()),
        .pAttachments = cb_attachments.data(),
        .blendConstants = {}
    };
    static_vector<VkDynamicState, 34> dynamic_states{
        VK_DYNAMIC_STATE_VIEWPORT,           VK_DYNAMIC_STATE_SCISSOR,
        VK_DYNAMIC_STATE_DEPTH_BIAS,         VK_DYNAMIC_STATE_BLEND_CONSTANTS,
        VK_DYNAMIC_STATE_DEPTH_BOUNDS,       VK_DYNAMIC_STATE_STENCIL_COMPARE_MASK,
        VK_DYNAMIC_STATE_STENCIL_WRITE_MASK, VK_DYNAMIC_STATE_STENCIL_REFERENCE,
        VK_DYNAMIC_STATE_LINE_WIDTH,
    };
    if (key.state.extended_dynamic_state) {
        static constexpr std::array extended{
            VK_DYNAMIC_STATE_CULL_MODE_EXT,
            VK_DYNAMIC_STATE_FRONT_FACE_EXT,
            VK_DYNAMIC_STATE_DEPTH_TEST_ENABLE_EXT,
            VK_DYNAMIC_STATE_DEPTH_WRITE_ENABLE_EXT,
            VK_DYNAMIC_STATE_DEPTH_COMPARE_OP_EXT,
            VK_DYNAMIC_STATE_DEPTH_BOUNDS_TEST_ENABLE_EXT,
            VK_DYNAMIC_STATE_STENCIL_TEST_ENABLE_EXT,
            VK_DYNAMIC_STATE_STENCIL_OP_EXT,
            VK_DYNAMIC_STATE_PRIMITIVE_TOPOLOGY_EXT,
        };
        dynamic_states.insert(dynamic_states.end(), extended.begin(), extended.end());

        // VK_DYNAMIC_STATE_VERTEX_INPUT_BINDING_STRIDE_EXT
        if (!key.state.dynamic_vertex_input) {
            dynamic_states.push_back(VK_DYNAMIC_STATE_VERTEX_INPUT_BINDING_STRIDE_EXT);
        }
    }

    // VK_DYNAMIC_STATE_VERTEX_INPUT_EXT
    if (key.state.dynamic_vertex_input) {
        dynamic_states.push_back(VK_DYNAMIC_STATE_VERTEX_INPUT_EXT);
    }

    // EDS2 - Core (3 states)
    if (key.state.extended_dynamic_state_2) {
        static constexpr std::array extended2{
            VK_DYNAMIC_STATE_DEPTH_BIAS_ENABLE_EXT,
            VK_DYNAMIC_STATE_PRIMITIVE_RESTART_ENABLE_EXT,
            VK_DYNAMIC_STATE_RASTERIZER_DISCARD_ENABLE_EXT,
        };
        dynamic_states.insert(dynamic_states.end(), extended2.begin(), extended2.end());
    }

    // EDS2 - LogicOp (granular)
    if (key.state.extended_dynamic_state_2_logic_op) {
        dynamic_states.push_back(VK_DYNAMIC_STATE_LOGIC_OP_EXT);
    }

    // EDS3 - Blending (composite: 3 states)
    if (key.state.extended_dynamic_state_3_blend) {
        static constexpr std::array extended3{
            VK_DYNAMIC_STATE_COLOR_BLEND_ENABLE_EXT,
            VK_DYNAMIC_STATE_COLOR_BLEND_EQUATION_EXT,
            VK_DYNAMIC_STATE_COLOR_WRITE_MASK_EXT,
        };
        dynamic_states.insert(dynamic_states.end(), extended3.begin(), extended3.end());
    }

    // VK_EXT_color_write_enable fallback for fully on/off render targets when EDS3 blending is not available.
    if (!key.state.extended_dynamic_state_3_blend && key.state.color_write_enable_dynamic) {
        dynamic_states.push_back(VK_DYNAMIC_STATE_COLOR_WRITE_ENABLE_EXT);
    }

    // EDS3 - Enables (composite: per-feature)
    if (key.state.extended_dynamic_state_3_enables) {
        if (device.SupportsDynamicState3DepthClampEnable()) {
            dynamic_states.push_back(VK_DYNAMIC_STATE_DEPTH_CLAMP_ENABLE_EXT);
        }
        if (device.SupportsDynamicState3LogicOpEnable()) {
            dynamic_states.push_back(VK_DYNAMIC_STATE_LOGIC_OP_ENABLE_EXT);
        }
        if (device.SupportsDynamicState3LineRasterizationMode()) {
            dynamic_states.push_back(VK_DYNAMIC_STATE_LINE_RASTERIZATION_MODE_EXT);
        }
        if (device.SupportsDynamicState3ConservativeRasterizationMode()) {
            dynamic_states.push_back(VK_DYNAMIC_STATE_CONSERVATIVE_RASTERIZATION_MODE_EXT);
        }
        if (device.SupportsDynamicState3LineStippleEnable()) {
            dynamic_states.push_back(VK_DYNAMIC_STATE_LINE_STIPPLE_ENABLE_EXT);
        }
        if (device.SupportsDynamicState3AlphaToCoverageEnable()) {
            dynamic_states.push_back(VK_DYNAMIC_STATE_ALPHA_TO_COVERAGE_ENABLE_EXT);
        }
        if (device.SupportsDynamicState3AlphaToOneEnable()) {
            dynamic_states.push_back(VK_DYNAMIC_STATE_ALPHA_TO_ONE_ENABLE_EXT);
        }
    }

    const VkPipelineDynamicStateCreateInfo dynamic_state_ci{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
        .pNext = nullptr,
        .flags = 0,
        .dynamicStateCount = static_cast<u32>(dynamic_states.size()),
        .pDynamicStates = dynamic_states.data(),
    };
    [[maybe_unused]] const VkPipelineShaderStageRequiredSubgroupSizeCreateInfoEXT subgroup_size_ci{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO_EXT,
        .pNext = nullptr,
        .requiredSubgroupSize = GuestWarpSize,
    };
    static_vector<VkPipelineShaderStageCreateInfo, 5> shader_stages;
    for (size_t stage = 0; stage < Maxwell::MaxShaderStage; ++stage) {
        if (!spv_modules[stage]) {
            continue;
        }
        [[maybe_unused]] auto& stage_ci =
            shader_stages.emplace_back(VkPipelineShaderStageCreateInfo{
                .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                .pNext = nullptr,
                .flags = 0,
                .stage = MaxwellToVK::ShaderStage(Shader::StageFromIndex(stage)),
                .module = *spv_modules[stage],
                .pName = "main",
                .pSpecializationInfo = nullptr,
            });
    }
    VkPipelineCreateFlags flags{};
    if (device.IsKhrPipelineExecutablePropertiesEnabled() && Settings::values.renderer_debug.GetValue()) {
        flags |= VK_PIPELINE_CREATE_CAPTURE_STATISTICS_BIT_KHR;
    }
    if (uses_descriptor_buffer) {
        flags |= VK_PIPELINE_CREATE_DESCRIPTOR_BUFFER_BIT_EXT;
    }

    pipeline = device.GetLogical().CreateGraphicsPipeline({
        .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
        .pNext = nullptr,
        .flags = flags,
        .stageCount = static_cast<u32>(shader_stages.size()),
        .pStages = shader_stages.data(),
        .pVertexInputState = &vertex_input_ci,
        .pInputAssemblyState = &input_assembly_ci,
        .pTessellationState = &tessellation_ci,
        .pViewportState = &viewport_ci,
        .pRasterizationState = &rasterization_ci,
        .pMultisampleState = &multisample_ci,
        .pDepthStencilState = &depth_stencil_ci,
        .pColorBlendState = &color_blend_ci,
        .pDynamicState = &dynamic_state_ci,
        .layout = *pipeline_layout,
        .renderPass = render_pass,
        .subpass = 0,
        .basePipelineHandle = nullptr,
        .basePipelineIndex = 0,
    }, *pipeline_cache);

    // Log graphics pipeline creation
    if (GPU::Logging::IsActive()) {
        const std::string pipeline_info = std::format(
            "GraphicsPipeline created: stages={}, attachments={}",
            shader_stages.size(),
            color_blend_ci.attachmentCount
        );
        GPU::Logging::GPULogger::GetInstance().LogPipelineStateChange(pipeline_info);
    }
}

void GraphicsPipeline::Validate() {
    size_t num_images{};
    for (const auto& info : stage_infos) {
        num_images += Shader::NumDescriptors(info.texture_buffer_descriptors);
        num_images += Shader::NumDescriptors(info.image_buffer_descriptors);
        num_images += Shader::NumDescriptors(info.texture_descriptors);
        num_images += Shader::NumDescriptors(info.image_descriptors);
    }
    ASSERT(num_images == num_image_elements);
}

} // namespace Vulkan
