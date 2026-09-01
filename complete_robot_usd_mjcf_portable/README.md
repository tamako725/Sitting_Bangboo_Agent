# Complete Robot Portable Bundle

这是双臂、三支链颈部和双耳完整闭链机器人的自包含移植包。

## 目录

- `models/complete_robot_closed_chain.usd`：原始 Isaac Sim / OpenUSD 模型，作为不可变源资产；
- `models/complete_robot_closed_chain_calibrated_zero.usd`：方案一回退副本，烘焙理想刚体零位，保留原始底层关节角；
- `models/complete_robot_closed_chain_rebased_zero.usd`：默认方案二，同一理想姿态下 12 个主动关节的 Drive 零位重定义为 `0°`；
- `models/complete_robot_closed_chain.xml`：MuJoCo 3.11 MJCF；
- `assets/visual_meshes`：MJCF 的 33 个视觉 STL；
- `assets/collision_meshes`：MJCF 的 33 个碰撞 STL；
- `metadata`：结构、验证与 SHA-256 清单；
- `tools/validate_mjcf.py`：静止或正弦短步验证脚本。

## 使用

请复制或移动整个解压目录，不要只移动 `models`，因为 MJCF 使用包内相对资源路径。

Isaac Sim：默认打开 `models/complete_robot_closed_chain_rebased_zero.usd`。若需要回退底层关节帧重定义，打开
`models/complete_robot_closed_chain_calibrated_zero.usd`。原始资产仍保留为 `models/complete_robot_closed_chain.usd`。

MuJoCo：

```python
import mujoco
model = mujoco.MjModel.from_xml_path("models/complete_robot_closed_chain.xml")
data = mujoco.MjData(model)
```

可选验证：

```bash
python tools/validate_mjcf.py \
  --mjcf models/complete_robot_closed_chain.xml \
  --mode sine --duration 2 --gravity 9.81
```

模型结构：33 个机器人 body、23 hinge、9 tree ball joint、10 connect equality。
MJCF 本体不含 actuator；正弦控制仅由验证脚本临时施加。
颈部 `neck_yaw` 以 `assets/visual_meshes/neck yaw.STL` 中面积最大的平面为
几何标定基准。该面的 Mesh 局部法向为
`(-0.0095974, -0.1600371, 0.9870643)`，不等于 Mesh 局部 `+Z`。
`neck_1_3` RSS 输出平台与 `neck_yaw` 共用该安装面法向。USD 的 yaw
父/子关节帧相同，MJCF 也保留两者的零相对旋转；不再只对 yaw
子件进行单独找平。由任务空间解算器驱动 RSS 三支链，把 `neck_1_3` 主面作为
整个颈部的水平零位；此时 RSS 平台面与 yaw 面同时与地面平行，yaw
关节的世界运动轴为竖直方向。

`rebased_zero` 文件在每个主动 RevoluteJoint 的 customData 中保存
`bangboo:solverZeroOffsetDegrees`。Isaac 桥接器会自动从任务空间解算角中减去该零偏，
因此 Agent、ROS 和动作资产的 `roll/pitch/yaw=0` 含义不变。
