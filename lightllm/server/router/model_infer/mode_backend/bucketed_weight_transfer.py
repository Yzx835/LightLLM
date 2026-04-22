# Copyright 2025 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""
Bucketed weight transfer via ZMQ + IPC (or shared memory fallback).

Not recommended depending on vllm for this file.
"""

import gc
import logging
import os
from multiprocessing import shared_memory
from typing import Callable, TypedDict

import torch
import zmq
from torch.multiprocessing.reductions import reduce_tensor

# from verl.utils.device import get_device_id, get_device_name, get_torch_device

logger = logging.getLogger(__file__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "INFO"))

_DBG_PREFIX = "[BucketedWeightTransfer]"

def get_device_uuid(device_id: int) -> str:
    from vllm.platforms import current_platform
    return current_platform.get_device_uuid(device_id)

is_cuda_available = torch.cuda.is_available()

def get_device_name() -> str:
    """Function that gets the torch.device based on the current machine.
    This currently only supports CPU, CUDA, NPU.
    Returns:
        device
    """
    if is_cuda_available:
        device = "cuda"
    else:
        device = "cpu"
    return device


def get_torch_device() -> any:
    """Return the corresponding torch attribute based on the device type string.
    Returns:
        module: The corresponding torch device namespace, or torch.cuda if not found.
    """
    device_name = get_device_name()
    try:
        return getattr(torch, device_name)
    except AttributeError:
        logger.warning(f"Device namespace '{device_name}' not found in torch, try to load torch.cuda.")
        return torch.cuda

def get_device_id() -> int:
    """Return current device id based on the device type.
    Returns:
        device index
    """
    return get_torch_device().current_device()


def get_zmq_handle() -> str:
    return f"ipc:///tmp/rl-colocate-zmq-{get_device_uuid(get_device_id())}.sock"



class TensorMetadata(TypedDict):
    name: str
    shape: torch.Size
    dtype: torch.dtype
    offset: int


# copy from https://github.com/vllm-project/vllm/blob/main/examples/offline_inference/rlhf_utils.py
def rebuild_ipc(handle: tuple[Callable, tuple], device_id: int | None = None) -> torch.Tensor:
    func, args = handle
    list_args = list(args)
    if device_id is not None:
        # the key is to change device id to the current device id
        # in case two processes have different CUDA_VISIBLE_DEVICES
        list_args[6] = device_id
    buffer = func(*list_args)
    return buffer


def create_shared_memory(size: int, name: str):
    """Create shared memory for weight transfer. If already exists, attach to it."""
    try:
        shm = shared_memory.SharedMemory(name=name, create=True, size=size)
    except FileExistsError:
        shm = shared_memory.SharedMemory(name=name)
        assert shm.size >= size, f"Stale shm segment '{name}': expected {size} bytes, got {shm.size}"
    return shm


def rebuild_shared_memory(name: str, size: int, dtype=torch.uint8):
    """Rebuild tensor from shared memory."""
    shm = shared_memory.SharedMemory(name=name)
    tensor = torch.frombuffer(shm.buf[:size], dtype=dtype)

    return tensor, shm


class BucketedWeightSender:
    """
    Send model weights via bucketed IPC transfer over ZMQ.

    Packs weight tensors into a fixed-size communication buffer and sends them
    in buckets to the receiver. Supports CUDA IPC and shared memory fallback.

    Args:
        zmq_handle: ZMQ IPC socket path (e.g., "ipc:///tmp/rl-colocate-zmq-<uuid>.sock")
        bucket_size_mb: Communication buffer size in MB
        use_shm: Use shared memory instead of CUDA IPC (for NPU compatibility)
    """

    def __init__(
        self,
        zmq_handle: str,
        bucket_size_mb: int = 512,
        use_shm: bool = False,
    ):
        self.zmq_handle = zmq_handle
        self.bucket_size_mb = bucket_size_mb
        self.bucket_size = int(bucket_size_mb) << 20
        self.use_shm = use_shm

        self.zmq_context = zmq.Context.instance()
        self.socket = None
        self.buffer = None
        self.shm = None

    async def async_send_weights(self, weights):
        """
        Send weights to the receiver. Accepts a sync generator or async iterator.

        Args:
            weights: Generator or async iterator yielding (name, tensor) pairs
        """
        from verl.workers.rollout.utils import ensure_async_iterator

        try:
            print(
                f"{_DBG_PREFIX} Sender.async_send_weights start "
                f"zmq_handle={self.zmq_handle} bucket_size_mb={self.bucket_size_mb} use_shm={self.use_shm}"
            )
            self._init_socket()
            self._init_buffer()
            print(
                f"{_DBG_PREFIX} Sender buffer ready "
                f"buffer_shape={tuple(self.buffer.shape)} buffer_device={self.buffer.device}"
            )

            # send bucket weights
            offset = 0
            bucket_meta: dict[str, TensorMetadata] = {}
            bucket_idx = 0
            # dtype = PrecisionType.to_dtype(self.config.dtype)
            async for name, weight in ensure_async_iterator(weights):
                # model parameters are in fp32 full precision
                # (vermouth1992) we should not force cast weight here because some parameters
                # (such as moe gate) have to keep fp32 precision. If a weight is bf16 in the rollout side,
                # the rollout should automatically cast on demand. However, this would incur a higher weight
                # transfer volume.
                # weight = weight.to(dtype, non_blocking=True)

                # fill the tensor bucket
                if offset + weight.nbytes > self.bucket_size:
                    torch.cuda.synchronize()
                    print(
                        f"{_DBG_PREFIX} Sender flush bucket_idx={bucket_idx} "
                        f"n_tensors={len(bucket_meta)} used_bytes={offset} is_last=False"
                    )
                    self.socket.send_pyobj({"bucket_meta": bucket_meta, "is_last": False})
                    self.socket.recv()
                    bucket_meta = {}
                    offset = 0
                    bucket_idx += 1

                # TODO: slice embedding layer weight into chunks
                assert offset + weight.nbytes <= self.bucket_size, (
                    f"Weight {name}({weight.shape}, {weight.dtype}) is too large to fit in the bucket."
                    f"Please increase rollout.update_weights_bucket_megabytes({self.bucket_size_mb} MB)."
                )
                bucket_meta[name] = {
                    "name": name,
                    "shape": weight.shape,
                    "dtype": weight.dtype,
                    "offset": offset,
                }
                print(
                    f"{_DBG_PREFIX} Sender pack tensor name={name} shape={tuple(weight.shape)} "
                    f"dtype={weight.dtype} nbytes={weight.nbytes} offset={offset}"
                )
                self.buffer[offset : offset + weight.nbytes].copy_(weight.view(-1).view(torch.uint8), non_blocking=True)
                offset += weight.nbytes

            # send the last bucket
            torch.cuda.synchronize()
            print(
                f"{_DBG_PREFIX} Sender flush bucket_idx={bucket_idx} "
                f"n_tensors={len(bucket_meta)} used_bytes={offset} is_last=True"
            )
            self.socket.send_pyobj({"bucket_meta": bucket_meta, "is_last": True})
            self.socket.recv()
            print(f"{_DBG_PREFIX} Sender.async_send_weights done")
        finally:
            print(f"{_DBG_PREFIX} Sender._cleanup")
            self._cleanup()

    def _init_socket(self):
        """Initialize ZMQ REQ socket and bind."""
        print(f"{_DBG_PREFIX} Sender._init_socket bind REQ {self.zmq_handle}")
        self.socket = self.zmq_context.socket(zmq.REQ)
        self.socket.bind(self.zmq_handle)

    def _init_buffer(self):
        """build communication buffer"""
        print(f"{_DBG_PREFIX} Sender._init_buffer use_shm={self.use_shm} bucket_bytes={self.bucket_size}")
        buffer, shm = None, None
        if not self.use_shm:
            buffer = torch.empty(self.bucket_size, dtype=torch.uint8, device=f"{get_device_name()}:{get_device_id()}")
            handle = reduce_tensor(buffer)
            self.socket.send_pyobj(handle)
            print(f"{_DBG_PREFIX} Sender._init_buffer sent CUDA IPC handle, waiting recv")
        else:
            import uuid

            # Create unique name for shared memory
            shm_name = f"verl_weights_{uuid.uuid4().hex}"
            shm = create_shared_memory(self.bucket_size, shm_name)
            buffer = torch.frombuffer(shm.buf, dtype=torch.uint8)

            comm_metadata = {"name": shm_name, "size": self.bucket_size}
            self.socket.send_pyobj(comm_metadata)
            print(f"{_DBG_PREFIX} Sender._init_buffer sent shm metadata name={shm_name} size={self.bucket_size}")

        self.socket.recv()
        print(f"{_DBG_PREFIX} Sender._init_buffer peer ack recv done")
        self.buffer = buffer
        self.shm = shm

    def _cleanup(self):
        """clean up"""
        if self.socket is not None:
            self.socket.close()
            self.socket = None
        del self.buffer
        self.buffer = None
        if self.shm is not None:
            self.shm.close()
            self.shm.unlink()
            del self.shm
            self.shm = None
        gc.collect()
        torch.cuda.ipc_collect()
        torch.cuda.empty_cache()


class BucketedWeightReceiver:
    """
    Receive model weights via bucketed IPC transfer over ZMQ.

    Receives weight tensors from BucketedWeightSender and passes each
    bucket to a callback for processing (e.g., loading into the model).

    Args:
        zmq_handle: ZMQ IPC socket path (must match sender)
        device: Target device for received tensors
        use_shm: Use shared memory instead of CUDA IPC
    """

    def __init__(
        self,
        zmq_handle: str,
        device: torch.device,
        use_shm: bool = False,
    ):
        self.zmq_handle = zmq_handle
        self.device = device
        self.use_shm = use_shm

        self.zmq_context = zmq.Context.instance()
        self.socket = None
        self.buffer = None
        self.shm = None

    def receive_weights(self, on_bucket_received: callable):
        """
        Receive weights from sender and process each bucket via callback.

        Args:
            on_bucket_received: Callback function(weight_dict: dict[str, torch.Tensor]) called per bucket.
        """
        try:
            print(
                f"{_DBG_PREFIX} Receiver.receive_weights start "
                f"zmq_handle={self.zmq_handle} device={self.device} use_shm={self.use_shm}"
            )
            self._init_socket()
            self._init_buffer()

            # receive bucket and update weights
            recv_bucket_idx = 0
            while True:
                metadata = self.socket.recv_pyobj()
                n_keys = len(metadata["bucket_meta"])
                is_last = metadata["is_last"]
                print(
                    f"{_DBG_PREFIX} Receiver got bucket recv_bucket_idx={recv_bucket_idx} "
                    f"n_tensors={n_keys} is_last={is_last}"
                )
                weights, tensor = [], None
                for name, meta in metadata["bucket_meta"].items():
                    shape, dtype, offset = meta["shape"], meta["dtype"], meta["offset"]
                    size = dtype.itemsize * shape.numel()
                    # NOTE: we need to clone the tensor to release CUDA IPC memory
                    # but for shared memory, it's not necessary and if we do clone,
                    # it will cause extra memory copy overhead and slow down the process.
                    tensor = self.buffer[offset : offset + size].view(dtype=dtype).view(shape)
                    if not self.use_shm:
                        tensor = tensor.clone()
                    else:
                        tensor = tensor.to(self.device)
                    weights.append((name, tensor))
                    # print(
                    #     f"{_DBG_PREFIX} Receiver unpack name={name} shape={tuple(shape)} dtype={dtype} "
                    #     f"offset={offset} size_bytes={size} tensor_device={tensor.device}"
                    # )
                torch.cuda.synchronize()
                self.socket.send(b"")
                print(f"{_DBG_PREFIX} Receiver calling on_bucket_received n_tensors={len(weights)}")
                on_bucket_received(dict(weights))
                del weights, tensor
                recv_bucket_idx += 1
                if metadata["is_last"]:
                    print(f"{_DBG_PREFIX} Receiver.receive_weights last bucket processed, exit loop")
                    break
            print(f"{_DBG_PREFIX} Receiver.receive_weights done")
        finally:
            print(f"{_DBG_PREFIX} Receiver._cleanup")
            self._cleanup()

    def _init_socket(self):
        """Initialize ZMQ REP socket and connect."""
        print(f"{_DBG_PREFIX} Receiver._init_socket connect REP {self.zmq_handle}")
        self.socket = self.zmq_context.socket(zmq.REP)
        self.socket.connect(self.zmq_handle)

    def _init_buffer(self):
        """Receive and rebuild communication buffer from sender."""
        print(
            f"{_DBG_PREFIX} Receiver._init_buffer waiting comm_metadata "
            f"zmq_handle={self.zmq_handle} use_shm={self.use_shm} device={self.device}"
        )
        comm_metadata = self.socket.recv_pyobj()
        buffer, shm = None, None
        if not self.use_shm:
            handle = comm_metadata
            buffer = rebuild_ipc(handle, self.device.index)
            print(
                f"{_DBG_PREFIX} Receiver._init_buffer IPC buffer "
                f"dtype={buffer.dtype} shape={tuple(buffer.shape)} device={buffer.device}"
            )
            assert buffer.dtype == torch.uint8
        else:
            shm_name = comm_metadata["name"]
            shm_size = comm_metadata["size"]
            buffer, shm = rebuild_shared_memory(shm_name, shm_size, dtype=torch.uint8)
            print(
                f"{_DBG_PREFIX} Receiver._init_buffer SHM buffer "
                f"name={shm_name} size={shm_size} dtype={buffer.dtype} shape={tuple(buffer.shape)}"
            )
        self.socket.send(b"")
        print(f"{_DBG_PREFIX} Receiver._init_buffer ack sent to sender")
        self.buffer = buffer
        self.shm = shm

    def _cleanup(self):
        """clean up"""
        if self.socket is not None:
            self.socket.close()
            self.socket = None
        # Synchronize before releasing the buffer to ensure all async ops
        # referencing it (e.g. clone, .to()) have completed.
        torch.cuda.synchronize()
        del self.buffer
        self.buffer = None
        if self.shm is not None:
            self.shm.close()
            del self.shm
            self.shm = None
        gc.collect()
        torch.cuda.ipc_collect()
        torch.cuda.empty_cache()
