import matplotlib.pyplot as plt
from nuscenes.map_expansion.map_api import NuScenesMap

nusc_map = NuScenesMap(
    dataroot="/home2/lie/xy/MapTR/data/nuscenes",
    map_name="boston-seaport"
)

fig, ax = nusc_map.render_layers(
    [
        "drivable_area",
        "road_segment",
        "lane",
        "road_divider",
        "lane_divider",
        "ped_crossing",
    ],
    figsize=(12, 12)
)

ax.set_xlim(300, 500)
ax.set_ylim(1100, 1300)
ax.set_aspect("equal")

plt.savefig("official_hdmap.png", dpi=300, bbox_inches="tight")

fig, ax = plt.subplots(figsize=(12, 12))

# ================= 1. 绘制【线图层】（分隔线） =================
# 道路分隔线 (蓝色线，红色点)
for divider in nusc_map.road_divider:
    line = nusc_map.extract_line(divider['line_token'])
    x, y = line.xy
    ax.plot(x, y, 'b-', linewidth=1, alpha=0.6)
    ax.scatter(x, y, c='red', s=12, zorder=5)

# 车道分隔线 (绿色线，橙色点)
for divider in nusc_map.lane_divider:
    line = nusc_map.extract_line(divider['line_token'])
    x, y = line.xy
    ax.plot(x, y, 'g-', linewidth=1, alpha=0.6)
    ax.scatter(x, y, c='orange', s=12, zorder=5)

# ================= 2. 绘制【多边形图层】（人行道 & 道路边界） =================
# 人行横道 (青色线，紫色点)
for ped in nusc_map.ped_crossing:
    polygon = nusc_map.extract_polygon(ped['polygon_token'])
    if polygon.is_valid:
        # 提取多边形的外边界的所有坐标点
        x, y = polygon.exterior.xy
        ax.plot(x, y, color='cyan', linewidth=1.5)
        ax.scatter(x, y, c='purple', s=15, zorder=6)

# 道路分段边缘 / 马路牙子 (灰色线，黑色点)
# MapTR 论文里说的 road boundary (绿线) 通常就是由 road_segment 的轮廓截取而来的
for road in nusc_map.road_segment:
    polygon = nusc_map.extract_polygon(road['polygon_token'])
    if polygon.is_valid:
        # 外边缘 (exterior)
        x, y = polygon.exterior.xy
        ax.plot(x, y, color='gray', linewidth=1, linestyle='--')
        ax.scatter(x, y, c='black', s=10, zorder=4)
        
        # 注意：有些道路中间带有安全岛或镂空，还会包含内边缘 (interiors)
        for interior in polygon.interiors:
            ix, iy = interior.xy
            ax.plot(ix, iy, color='gray', linewidth=1, linestyle='--')
            ax.scatter(ix, iy, c='black', s=10, zorder=4)

# ================= 3. 限制视角并保存 =================
ax.set_xlim(300, 500)
ax.set_ylim(1100, 1300)
ax.set_aspect("equal")

plt.title("NuScenes All Map Layers: Raw Nodes & Edges")
plt.savefig("all_elements_nodes.png", dpi=300, bbox_inches="tight")
print("升级版打点图已保存至 all_elements_nodes.png！")