# Graph Report - /home/mytheo/project/并联测试耳朵_urdf1  (2026-09-01)

## Corpus Check
- Corpus is ~45,399 words - fits in a single context window. You may not need a graph.

## Summary
- 928 nodes · 2451 edges · 40 communities (38 shown, 2 thin omitted)
- Extraction: 100% EXTRACTED · 0% INFERRED · 0% AMBIGUOUS · INFERRED: 5 edges (avg confidence: 0.56)
- Token cost: 0 input · 0 output

## Community Hubs (Navigation)
- Collision Mesh Manifest
- Robot Collision Assets
- Closed Chain Kinematics
- Assembly Collision Assets
- USD Chain Builder
- Blender Workspace Analysis
- Mesh Geometry Metrics
- Base Link Decimation
- Source Mesh Metrics
- Boundary Trajectory
- Base Link Bounds
- Task Space Controller
- Assembly USD Builder
- MJCF Robot Builder
- Collision Mesh Generator
- Collision Geometry Metrics
- Decimation Geometry Metrics
- Mesh Source Metrics
- Arm Mesh Manifest
- Isaac Assembly Viewer
- Collision Mesh Topology
- Workspace Boundary Solver
- Robot USD Builder
- Portable Bundle Packaging
- MJCF Validation
- STL Mesh Repair
- Workspace Edge Motion
- Collision Profile Manifest
- Robot Asset Preparation
- Right Arm Mesh Assets
- Left Arm Root Mesh
- Left Arm Branch Mesh
- Left Arm Roll Mesh
- Right Arm Root Mesh
- Right Arm Platform Mesh
- MJCF Physics Tests
- Isaac Closed Chain Guide
- URDF Conversion Workflow

## God Nodes (most connected - your core abstractions)
1. `main()` - 18 edges
2. `main()` - 17 edges
3. `main()` - 15 edges
4. `bbox` - 14 edges
5. `bbox` - 14 edges
6. `bbox` - 14 edges
7. `bbox` - 14 edges
8. `bbox` - 14 edges
9. `bbox` - 14 edges
10. `bbox` - 14 edges

## Surprising Connections (you probably didn't know these)
- `test_joint_limit_guard()` --references--> `CompleteRobotKinematics`  [EXTRACTED]
  tests/test_closed_chain_task_kinematics.py → scripts/closed_chain_kinematics.py
- `test_neck_nominal_and_round_trip()` --references--> `CompleteRobotKinematics`  [EXTRACTED]
  tests/test_closed_chain_task_kinematics.py → scripts/closed_chain_kinematics.py
- `test_recommended_sine_path_stays_on_one_assembly_branch()` --references--> `CompleteRobotKinematics`  [EXTRACTED]
  tests/test_closed_chain_task_kinematics.py → scripts/closed_chain_kinematics.py
- `robot()` --references--> `CompleteRobotKinematics`  [EXTRACTED]
  tests/test_closed_chain_task_kinematics.py → scripts/closed_chain_kinematics.py
- `test_five_bar_nominal_and_round_trip()` --references--> `CompleteRobotKinematics`  [EXTRACTED]
  tests/test_closed_chain_task_kinematics.py → scripts/closed_chain_kinematics.py

## Import Cycles
- None detected.

## Communities (40 total, 2 thin omitted)

### Community 0 - "Collision Mesh Manifest"
Cohesion: 0.05
Nodes (84): actual_total_triangles, decimated_geometry_before_shrink, output, sha256, source, source_geometry, source_sha256, target_triangles (+76 more)

### Community 1 - "Robot Collision Assets"
Cohesion: 0.06
Nodes (76): decimated_geometry_before_shrink, output, sha256, source, source_sha256, target_triangles, blender_version, bbox (+68 more)

### Community 2 - "Closed Chain Kinematics"
Cohesion: 0.08
Nodes (44): actuator_sphere_position(), _align_positive_z(), axis_rotation(), demo_output_angles(), finite_difference(), five_bar_geometries(), FiveBarGeometry, FiveBarKinematics (+36 more)

### Community 3 - "Assembly Collision Assets"
Cohesion: 0.08
Nodes (58): collision_geometry, max, blender_version, bbox, boundary_edges, edges, non_manifold_edges, signed_volume (+50 more)

### Community 4 - "USD Chain Builder"
Cohesion: 0.10
Nodes (48): body_mesh_colliders(), clear_broad_self_collision_filter(), closure_errors(), configure_adjacent_collision_filters(), configure_collision_approximations(), configure_coordinate_mode(), configure_rigid_body_solver(), copy_joint_frames() (+40 more)

### Community 5 - "Blender Workspace Analysis"
Cohesion: 0.11
Nodes (37): BVHTree, align_positive_z(), augment_existing_summary(), axis_angle(), bisect_boolean(), branch_near(), CollisionChecker, global_interval_statistics() (+29 more)

### Community 6 - "Mesh Geometry Metrics"
Cohesion: 0.15
Nodes (40): source_geometry, max, min, size, source_geometry, source_geometry, output, sha256 (+32 more)

### Community 7 - "Base Link Decimation"
Cohesion: 0.16
Nodes (39): decimated_geometry_before_shrink, output, sha256, source, source_sha256, target_triangles, min, bbox (+31 more)

### Community 8 - "Source Mesh Metrics"
Cohesion: 0.16
Nodes (39): source_geometry, size, source_geometry, output, sha256, source, source_geometry, source_sha256 (+31 more)

### Community 9 - "Boundary Trajectory"
Cohesion: 0.13
Nodes (33): BoundaryPose, collision_boundary_output_angles(), CollisionBoundaryTrajectory, Path, Periodic, constant-angular-arc-length row/pitch boundary trajectory. During…, Return ``(row, pitch)`` radians for the collision boundary demo., configure_demo_gravity(), create_active_drives() (+25 more)

### Community 10 - "Base Link Bounds"
Cohesion: 0.19
Nodes (34): collision_geometry, output, sha256, source, source_sha256, target_triangles, max, min (+26 more)

### Community 11 - "Task Space Controller"
Cohesion: 0.12
Nodes (30): fixture, parametrize, CompleteRobotKinematics, NeckSolution, Closure, configure_zero_gravity(), create_drives(), create_monitor() (+22 more)

### Community 12 - "Assembly USD Builder"
Cohesion: 0.17
Nodes (25): add_revolute_closure(), add_spherical_closure(), closure_errors(), ensure_child(), find_joint_prim(), main(), make_import_urdf(), mechanism_joints() (+17 more)

### Community 13 - "MJCF Robot Builder"
Cohesion: 0.19
Nodes (21): build_mjcf(), build_topology(), ConnectClosure, contact_exclusions(), FiveBarSpec, fmt(), main(), merged_sources() (+13 more)

### Community 14 - "Collision Mesh Generator"
Cohesion: 0.24
Nodes (20): Object, bbox(), decimate(), export_stl(), geometry_stats(), import_stl(), main(), parse_args() (+12 more)

### Community 15 - "Collision Geometry Metrics"
Cohesion: 0.52
Nodes (20): collision_geometry, bbox, boundary_edges, edges, non_manifold_edges, signed_volume, triangles, vertices (+12 more)

### Community 16 - "Decimation Geometry Metrics"
Cohesion: 0.52
Nodes (20): decimated_geometry_before_shrink, bbox, boundary_edges, edges, non_manifold_edges, signed_volume, triangles, vertices (+12 more)

### Community 17 - "Mesh Source Metrics"
Cohesion: 0.52
Nodes (20): source_geometry, source_geometry, source_geometry, source_geometry, source_geometry, source_geometry, source_geometry, source_geometry (+12 more)

### Community 18 - "Arm Mesh Manifest"
Cohesion: 0.11
Nodes (18): output, sha256, source, source_sha256, target_triangles, output, sha256, source (+10 more)

### Community 19 - "Isaac Assembly Viewer"
Cohesion: 0.22
Nodes (17): ActiveJoint, Closure, closure_errors(), configure_zero_gravity(), create_closure_monitor(), create_drives(), find_body(), find_joint() (+9 more)

### Community 20 - "Collision Mesh Topology"
Cohesion: 0.47
Nodes (17): collision_geometry, collision_geometry, collision_geometry, collision_geometry, collision_geometry, collision_geometry, min, bbox (+9 more)

### Community 21 - "Workspace Boundary Solver"
Cohesion: 0.23
Nodes (16): analyze_workspace(), _bisect_transition(), feasibility_margin(), _interval_records(), intervals_from_samples(), _leg_terms(), main(), parse_args() (+8 more)

### Community 22 - "Robot USD Builder"
Cohesion: 0.20
Nodes (15): add_revolute_closure(), ensure_child(), main(), make_import_urdf(), parse_args(), Element, Namespace, Path (+7 more)

### Community 23 - "Portable Bundle Packaging"
Cohesion: 0.49
Nodes (10): copy_mesh_assets(), create_zip(), file_manifest(), main(), Path, rewrite_mjcf(), sha256(), usd_environment() (+2 more)

### Community 24 - "MJCF Validation"
Cohesion: 0.31
Nodes (8): MjData, MjModel, closure_errors(), DrivenJoint, main(), parse_args(), Namespace, ndarray

### Community 25 - "STL Mesh Repair"
Cohesion: 0.42
Nodes (8): geometric_normals(), main(), parse_args(), Namespace, ndarray, Path, read_binary_stl(), write_binary_stl()

### Community 26 - "Workspace Edge Motion"
Cohesion: 0.31
Nodes (8): load_workspace_edge_path(), ndarray, Path, Blend from zero to the edge once, then repeatedly traverse the edge., Return a closed row/pitch polyline inset from the reachable boundary. The…, Sample a closed polyline at normalized constant-arclength ``phase``., sample_closed_polyline(), workspace_edge_output_angles()

### Community 27 - "Collision Profile Manifest"
Cohesion: 0.25
Nodes (7): blender_version, generator, output_directory, profile, scale_about_volume_centroid, source_directory, target_total_triangles

### Community 28 - "Robot Asset Preparation"
Cohesion: 0.57
Nodes (7): as_mesh(), build_combined_neck_yaw(), main(), Path, replace_symlink(), sha256(), Trimesh

### Community 29 - "Right Arm Mesh Assets"
Cohesion: 0.29
Nodes (7): Right arm 1-2, collision_geometry, output, sha256, source, source_sha256, target_triangles

### Community 30 - "Left Arm Root Mesh"
Cohesion: 0.33
Nodes (6): output, sha256, source, source_sha256, target_triangles, Left arm 1-1

### Community 31 - "Left Arm Branch Mesh"
Cohesion: 0.33
Nodes (6): output, sha256, source, source_sha256, target_triangles, Left arm 2-1

### Community 32 - "Left Arm Roll Mesh"
Cohesion: 0.33
Nodes (6): output, sha256, source, source_sha256, target_triangles, Left arm roll

### Community 33 - "Right Arm Root Mesh"
Cohesion: 0.33
Nodes (6): Right arm 1-1, output, sha256, source, source_sha256, target_triangles

### Community 34 - "Right Arm Platform Mesh"
Cohesion: 0.33
Nodes (6): Right arm 1-3, output, sha256, source, source_sha256, target_triangles

### Community 35 - "MJCF Physics Tests"
Cohesion: 0.53
Nodes (5): Path, test_complete_robot_remains_closed_and_stationary_without_gravity(), test_complete_robot_sine_motion_is_finite_and_remains_closed(), test_generated_complete_robot_mjcf_has_expected_closed_chain_structure(), test_generated_complete_robot_mjcf_loads_in_mujoco()

## Knowledge Gaps
- **232 isolated node(s):** `generator`, `blender_version`, `source_directory`, `output_directory`, `scale_about_volume_centroid` (+227 more)
  These have ≤1 connection - possible missing edges or undocumented components.
- **2 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `meshes` connect `Robot Collision Assets` to `Mesh Geometry Metrics`?**
  _High betweenness centrality (0.007) - this node is a cross-community bridge._
- **Why does `meshes` connect `Assembly Collision Assets` to `Source Mesh Metrics`, `Base Link Decimation`?**
  _High betweenness centrality (0.007) - this node is a cross-community bridge._
- **Why does `meshes` connect `Arm Mesh Manifest` to `Left Arm Roll Mesh`, `Right Arm Root Mesh`, `Right Arm Platform Mesh`, `Base Link Bounds`, `Collision Profile Manifest`, `Right Arm Mesh Assets`, `Left Arm Root Mesh`, `Left Arm Branch Mesh`?**
  _High betweenness centrality (0.007) - this node is a cross-community bridge._
- **What connects `generator`, `blender_version`, `source_directory` to the rest of the system?**
  _232 weakly-connected nodes found - possible documentation gaps or missing edges._
- **Should `Collision Mesh Manifest` be split into smaller, more focused modules?**
  _Cohesion score 0.05434173669467787 - nodes in this community are weakly interconnected._
- **Should `Robot Collision Assets` be split into smaller, more focused modules?**
  _Cohesion score 0.05570745044429255 - nodes in this community are weakly interconnected._
- **Should `Closed Chain Kinematics` be split into smaller, more focused modules?**
  _Cohesion score 0.08312020460358056 - nodes in this community are weakly interconnected._