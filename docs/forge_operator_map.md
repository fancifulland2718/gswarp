# Warp–Forge operator correspondence

The table tracks the raster, flow, SSIM and KNN device operators, including native CUDA subgroup helpers. Each row names a decorated Warp definition and its Forge device implementation in `gswarp/_internal/backends/forge/`. A row can span multiple kernels or share a specialized kernel with another row. Intermediate buffers use each backend's own layout.

The source-inventory test checks both sides of every row. The CUDA tests exercise the numerical contracts separately: projected candidate masks/NDC/depth, masked packing, nine tile-list configurations, Flow auxiliaries and adjoints, native raster/SSIM/KNN comparisons, and the exact Morton search. 2DGS shares differentiable Torch geometry and has no registered Warp surfel kernels.

## gswarp/_internal/backends/warp/ssim.py

| Warp definition | Forge definitions | Contract |
| --- | --- | --- |
| `_gw` | `ssim.gaussian_weight` | 11 symmetric weights |
| `_fwd_h` | `ssim._horizontal` | Horizontal moments, including sum of squares |
| `_fwd_v_train_tiled` | `ssim._vertical` | same, train=True |
| `_fwd_v_infer` | `ssim._vertical` | same, train=False |
| `_fwd_v_infer_valid` | `ssim._vertical` | valid, train=False |
| `_fwd_v_train_valid` | `ssim._vertical` | valid, train=True |
| `_bwd_h_scalar` | `ssim._adjoint_x` | same |
| `_bwd_h_scalar_valid` | `ssim._adjoint_x` | valid |
| `_bwd_v` | `ssim._adjoint_y` | Vertical adjoint of first image |
| `_bwd_v_tiled` | `ssim._adjoint_y` | Same adjoint in a dense image traversal |

## gswarp/_internal/backends/warp/knn.py

| Warp definition | Forge definitions | Contract |
| --- | --- | --- |
| `prep_morton` | `morton.spread_bits` | Expand ten bits into interleaved lanes |
| `coord_to_morton` | `morton.morton_code` | 30-bit spatial key |
| `dist_box_point` | `morton.box_distance` | Squared point-to-AABB lower bound |
| `_coord2morton_kernel` | `morton.encode` | Generate keys |
| `_gather_sorted_soa_kernel` | `morton.gather` | Gather sorted vector points |
| `_box_min_max_kernel` | `morton.box_bounds` | Atomic box bounds |
| `_box_mean_dist_kernel` | `morton.search` | Seed and prune exact 3-NN |

## gswarp/_internal/backends/warp/backward_kernels.py

| Warp definition | Forge definitions | Contract |
| --- | --- | --- |
| `_fused_backward_accumulate_warp_kernel` | `geometry.project_backward`, `appearance.backward` | Sum position adjoints and write the screen-space proxy |
| `_fused_backward_preprocess_accumulate_warp_kernel` | `geometry.project_backward`, `geometry.covariance_backward`, `appearance.backward` | Projection, covariance, scale/rotation and SH chain |
| `_count_rgb_hits` | `tiles_subgroup.group_any`, `tiles_subgroup.backward` | Warp counts valid lanes to select direct writes for sparse steps. Forge skips empty groups and reduces every contributing step. |
| `_backward_rgb_from_sh_v3_warp_kernel` | `appearance.backward` | Vector-coefficient SH adjoint |
| `_backward_rgb_from_sh_warp_kernel` | `appearance.backward` | Flat coefficients viewed as RGB triples |
| `_backward_render_tiles_warp32_kernel` | `tiles.backward`, `tiles_warp32.backward`, `tiles_subgroup.backward` | Reverse pixel contributions, with subgroup gradient reduction on eligible Vulkan devices |
| `_backward_cov2d_warp_kernel` | `geometry.project_backward` | Covariance and its camera-position contribution |
| `_backward_projected_means_warp_kernel` | `geometry.project_backward` | Projected-center and depth adjoints |
| `_backward_cov3d_from_scale_rotation_warp_kernel` | `geometry.covariance_backward` | Scale and quaternion adjoints |

## gswarp/_internal/backends/warp/binning_kernels.py

| Warp definition | Forge definitions | Contract |
| --- | --- | --- |
| `_prepare_depth_sort_payload_warp_kernel` | `tiles.depth_payload` | Depth and stable point/count payload on CUDA. Host tensors use a signed depth-bit view. |
| `_unpack_depth_sort_payload_warp_kernel` | `tiles.unpack_payload` | Restore sorted point IDs and counts. Host tensors gather the counts directly. |
| `_recount_covered_tiles_warp_kernel` | `geometry.snug_rect`, `tiles.build_coverage`, `tiles.emit` | Store the accepted integer spans or mask and emit from the same records |
| `_emit_tile_ids_for_coverage_wp` | `tiles.emit_pair`, `tiles.emit` | Unpacked tile-ID emission |
| `_emit_packed_keys_for_coverage_wp` | `tiles.emit_pair`, `tiles.emit` | Fused tile/depth key emission |
| `_gather_i32_by_index_warp_kernel` | `tiles.gather_ids` | Gather int32 values by sorted permutation |
| `_duplicate_with_keys_warp_kernel` | `tiles.emit` | Unordered input, tile-only keys |
| `_duplicate_with_packed_keys_warp_kernel` | `tiles.emit` | Unordered input, packed keys |
| `_duplicate_with_keys_from_order_warp_kernel` | `tiles.emit` | Depth-ordered input, tile-only keys |
| `_pack_binning_keys_warp_kernel` | `tiles.pack_keys` | Pack existing tile IDs and float depth bits |
| `_identify_tile_ranges_warp_kernel` | `tiles.ranges`, `tiles.export_ranges` | Tile-only keys. The host path uses sorted (tile, emission slot) transitions. |
| `_identify_tile_ranges_from_packed_keys_warp_kernel` | `tiles.ranges`, `tiles.export_ranges` | Packed 64-bit tile/depth keys on host or Vulkan device storage |

## gswarp/_internal/backends/warp/flow_kernels.py

| Warp definition | Forge definitions | Contract |
| --- | --- | --- |
| `_fused_flow_grad_prep_warp_kernel` | `geometry.flow_gradients` | Combine render and metadata gradients before projection |
| `_render_tiles_tiled256_warp_kernel` | `tiles.render`, `tiles_warp32.render` | First K accepted contributors, weights and offsets |

## gswarp/_internal/backends/warp/math_kernels.py

| Warp definition | Forge definitions | Contract |
| --- | --- | --- |
| `_cov2d_from_scale_rotation_gram_wp` | `geometry.scale_rotation_factor`, `geometry.projected_gram`, `geometry.project` | Screen covariance including the diagonal low-pass term |
| `_compute_power` | `tiles.power_at` | Conic quadratic exponent |
| `depth_feature` | `tiles.depth_feature` | Per-contributor camera depth or reciprocal depth |
| `depth_feature_grad` | `tiles.depth_feature_grad` | Direct camera-depth derivative of the selected channel |
| `_compute_alpha` | `tiles.sample` | Opacity times Gaussian, capped at 0.99 |
| `_ndc_to_pix_wp` | `geometry.ndc_to_pixel` | Pixel-center convention |
| `_dnormvdv_wp` | `appearance.normalized_adjoint` | Normalization adjoint including its near-zero guard |
| `_conic_denom2inv_wp` | `geometry.inverse_determinant_squared` | Regularized reciprocal |
| `_conservative_cull_radius_from_cov3d_wp` | `geometry.covariance_bound` | Maximum absolute row sum |
| `_preprocess_radius_upper_wp` | `geometry.radius_bound` | Conservative pixel radius |
| `_compute_tile_rect_wp` | `geometry.tile_rect` | Geometric rectangle |
| `_compute_tile_rect_compat_snugbox_cov2d_wp` | `geometry.snug_rect`, `geometry.project` | Clipped, padded opacity rectangle and empty threshold |
| `_conic_q_wp` | `coverage.quadratic` | Symmetric quadratic form |
| `_conic_rect_intersects_tile_wp` | `coverage.intersects` | Minimum over pixel-center tile bounds |
| `_accutile_band_interval_wp` | `coverage.band_interval` | Band boundaries and ellipse extrema |
| `_count_covered_tiles_wp` | `tiles.build_coverage` | Count the accepted tiles while storing the coverage decisions |
| `_preprocess_rect_visible_wp` | `geometry.in_grid`, `geometry.ndc_to_pixel` | Conservative rectangle visibility |

## gswarp/_internal/backends/warp/preprocess_kernels.py

| Warp definition | Forge definitions | Contract |
| --- | --- | --- |
| `_cov3d_from_scale_rotation_warp_kernel` | `geometry.covariance` | Standalone packed covariance |
| `_fused_project_cov3d_cov2d_preprocess_sr_warp_kernel` | `geometry.project` | Fused SR covariance/Gram/projection |
| `_forward_rgb_from_sh_v3_warp_kernel` | `appearance.evaluate` | SH and pre-clamp RGB; negativity carries the clamp mask |
| `_cov2d_preprocess_masked_pack_warp_kernel` | `geometry.project` | Masked covariance with supplied NDC and view depth |
| `_cov2d_preprocess_masked_pack_scale_rotation_warp_kernel` | `geometry.project` | Masked scale/rotation Gram with supplied NDC and view depth |
| `_project_visible_points_warp_kernel` | `geometry.project_candidates` | Near-plane mask, all NDCs and depths |
| `_project_preprocess_visible_points_cov_warp_kernel` | `geometry.project_candidates` | Covariance-bounded mask, valid NDCs and depths |
| `_project_preprocess_visible_points_scale_warp_kernel` | `geometry.project_candidates` | Scale-bounded mask, valid NDCs and depths |

## gswarp/_internal/backends/warp/render_kernels.py

| Warp definition | Forge definitions | Contract |
| --- | --- | --- |
| `_render_tiles_tiled256_warp_kernel` | `tiles.render`, `tiles_warp32.render` | RGB, weighted depth, alpha and the last successful contribution |


## gswarp/_internal/backends/warp/pixel_kernels.py

| Warp definition | Forge definitions | Contract |
| --- | --- | --- |
| `render_pixels` | `tiles.render` | Ordered independent pixels and optional Flow contributors |
| `backward_pixels` | `tiles.backward` | Per-pixel adjoint and accumulation into point gradients |

## gswarp/_internal/backends/warp/rgb_subgroup.py

| Warp definition | Forge definitions | Contract |
| --- | --- | --- |
| `group_max` | `tiles_subgroup.group_max` | Last contributor across neighboring pixels |
| `_group_sum` | `tiles_subgroup.group_sum` | Sum one gradient component across the group |
| `add_rgb_gradients` | `tiles_subgroup.backward` | The group leader accumulates position, conic, opacity and RGB derivatives |

## gswarp/_internal/backends/warp/deterministic.py

| Warp definition | Forge definitions | Contract |
| --- | --- | --- |
| `_sum_references` | `tiles.accumulate_adjoint`, `tiles_subgroup.backward` | Accumulate tile contributions into per-Gaussian gradients. Warp's optional deterministic mode sums references in tile order. Forge accumulates during raster backward and supports manual mode. |
