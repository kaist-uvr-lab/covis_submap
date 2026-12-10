GPU0_UUID = 'GPU-e87ace67-d816-41b2-5444-743c700186e8'

def validate_launch(gpu_uuid, mounts):
    if gpu_uuid != GPU0_UUID: raise ValueError('Only physical GPU0 UUID is permitted')
    for source, dest, mode in mounts:
        if 'thirdparty/kv_tracker' in source.replace('\\', '/'):
            raise ValueError('Live KV source must not be mounted; use an isolated copy')
        if dest in ['/gt', '/gt-out'] or 'gt_out' in source:
            raise ValueError('GT cannot be mounted during inference')
        if mode not in ['ro', 'rw'] or (mode == 'rw' and dest not in ['/out', '/cache']):
            raise ValueError('Only dedicated output/cache mounts may be writable')

