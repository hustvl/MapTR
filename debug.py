from nuscenes.map_expansion.map_api import NuScenesMap

nusc_map = NuScenesMap(
    dataroot="/home2/lie/xy/MapTR/data/nuscenes",
    map_name="singapore-onenorth"
)

print(nusc_map.non_geometric_layers)
print(nusc_map.geometric_layers)