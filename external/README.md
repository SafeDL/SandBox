# External Dependencies

This directory vendors source directories that were previously referenced outside MMRHP_open.

Synced directories:
- op_bridge -> external/op_bridge
- packages/1_vive_tracker -> external/packages/1_vive_tracker
- packages/7_autoware_comm -> external/packages/7_autoware_comm
- source_code/tracker2carla -> external/source_code/tracker2carla
- Workspace/autoware/.../pose_twist_fusion_filter -> external/workspace_autoware/launch/tier4_localization_launch/launch/pose_twist_fusion_filter
- op_agent startup shim -> external/op_agent
- portable Town10HD CARLA + Autoware configuration and map -> external/autoware_carla
- MMRHP/experiment/_Sys/RANSAC_SVD_Deformation_results* -> experiment/_Sys/RANSAC_SVD_Deformation_results*
- MMRHP/experiment/_Sys/RSR_results_1205 -> experiment/_Sys/RSR_results_1205

Sync command:

./tools/sync_external_dependencies.sh

Not copied automatically:
- /opt/ros/humble
- CARLA installation referenced via CARLA_ROOT / CARLA_UE4_ROOT
- Autoware runtime, source, build, install, and log trees referenced via AUTOWARE_ROOT
- OP ROS plugins workspace referenced via OP_ROS_PLUGINS_ROOT
- Scenario runner and other runtime roots referenced through environment variables
- Legacy or additional Autoware maps under external/op_agent/autoware-contents/maps

Those remain environment-level dependencies and should be provisioned separately on the target machine.
