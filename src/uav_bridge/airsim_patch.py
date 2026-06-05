"""
cosysairsim msgpack bytes→str 补丁

cosysairsim 的 from_msgpack 处理 bytes key 时会崩溃。
此模块在 import 时自动 patch 所有受影响的类型。
"""
import cosysairsim.types as airsim_types


def _bytes_to_str(obj):
    """递归转换 msgpack bytes key → str key (保留 binary values 不变)"""
    if isinstance(obj, bytes):
        # Only decode bytes that look like ASCII text (dict keys)
        try:
            return obj.decode('utf-8')
        except UnicodeDecodeError:
            return obj  # binary data, keep as bytes
    if isinstance(obj, dict):
        return {_bytes_to_str(k): _bytes_to_str(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_bytes_to_str(x) for x in obj]
    return obj


def _patch_class(cls):
    """替换类的 from_msgpack 方法, 先转换 bytes keys"""
    if not hasattr(cls, 'from_msgpack'):
        return
    original = cls.from_msgpack

    @classmethod
    def patched(cls2, msgpack_data):
        data = _bytes_to_str(msgpack_data)
        return original.__func__(cls2, data)

    cls.from_msgpack = patched


# Patch all types with from_msgpack
_to_patch = [
    'MultirotorState', 'Vector3r', 'Quaternionr', 'GeoPoint',
    'KinematicsState', 'GpsData', 'ImageResponse',
    'CollisionInfo', 'RotorStates', 'RCData',
    'LandedState', 'CarState', 'CarControls',
]
for name in _to_patch:
    if hasattr(airsim_types, name):
        _patch_class(getattr(airsim_types, name))
