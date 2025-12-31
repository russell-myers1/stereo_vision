#!/usr/bin/env python3
import ctypes
import numpy as np
import cv2
import tensorrt as trt
from cuda import cudart


MEAN = 127.5
STD  = 128.0


def ck(ret, name="cuda"):
    if isinstance(ret, tuple):
        err = ret[0]
        out = ret[1:]
    else:
        err = ret
        out = ()
    if err != 0:
        raise RuntimeError(f"{name} failed with error code {err}")
    if len(out) == 0:
        return None
    if len(out) == 1:
        return out[0]
    return out


def vol(shape):
    v = 1
    for d in shape:
        v *= int(d)
    return int(v)


def trt_dtype_to_np(dt):
    if dt == trt.DataType.FLOAT:
        return np.float32
    if dt == trt.DataType.HALF:
        return np.float16
    if dt == trt.DataType.INT32:
        return np.int32
    if dt == trt.DataType.INT8:
        return np.int8
    raise TypeError(f"Unsupported TRT dtype: {dt}")


def make_blob(img_bgr, out_dtype, input_hw):
    # input_hw = (W,H)
    ddepth = cv2.CV_16F if out_dtype == np.float16 else cv2.CV_32F
    blob = cv2.dnn.blobFromImage(
        img_bgr,
        1.0 / STD,
        input_hw,
        (MEAN, MEAN, MEAN),
        swapRB=True,
        crop=False,
        ddepth=ddepth,
    )
    return blob


def distance2bbox_np(points, distance):
    # points: (K,2), distance: (K,4)
    x1 = points[:, 0] - distance[:, 0]
    y1 = points[:, 1] - distance[:, 1]
    x2 = points[:, 0] + distance[:, 2]
    y2 = points[:, 1] + distance[:, 3]
    return np.stack([x1, y1, x2, y2], axis=-1)


def distance2kps_np(points, distance):
    # points: (K,2), distance: (K,10) -> 5 keypoints
    preds = []
    for i in range(0, distance.shape[1], 2):
        px = points[:, 0] + distance[:, i]
        py = points[:, 1] + distance[:, i + 1]
        preds.append(px)
        preds.append(py)
    return np.stack(preds, axis=-1)  # (K,10)


def nms_numpy(dets, thresh):
    # dets: (N,5) [x1,y1,x2,y2,score]
    x1 = dets[:, 0]
    y1 = dets[:, 1]
    x2 = dets[:, 2]
    y2 = dets[:, 3]
    scores = dets[:, 4]

    areas = (x2 - x1 + 1.0) * (y2 - y1 + 1.0)
    order = scores.argsort()[::-1]

    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(i)

        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])

        w = np.maximum(0.0, xx2 - xx1 + 1.0)
        h = np.maximum(0.0, yy2 - yy1 + 1.0)
        inter = w * h
        ovr = inter / (areas[i] + areas[order[1:]] - inter + 1e-12)

        inds = np.where(ovr <= thresh)[0]
        order = order[inds + 1]
    return keep


class SCRFD_TRT:
    """
    TensorRT runner + SCRFD decode for your 640x640 kps engine.
    Single-thread use only (one context/stream).
    """
    def __init__(self, engine_path: str, det_thresh=0.5, nms_thresh=0.4):
        self.engine_path = engine_path
        self.det_thresh = float(det_thresh)
        self.nms_thresh = float(nms_thresh)

        self.logger  = trt.Logger(trt.Logger.ERROR)
        self.runtime = trt.Runtime(self.logger)

        with open(self.engine_path, "rb") as f:
            self.engine = self.runtime.deserialize_cuda_engine(f.read())
        if self.engine is None:
            raise RuntimeError("Failed to deserialize engine")

        self.ctx = self.engine.create_execution_context()
        if self.ctx is None:
            raise RuntimeError("Failed to create execution context")

        self.stream = ck(cudart.cudaStreamCreate(), "cudaStreamCreate")

        self.host = {}
        self.dev  = {}

        self.input_name = None
        self.input_dtype = None
        self.input_shape = None  # (1,3,640,640)
        
        self.input_hw = None     # (640,640)

        # Allocate all IO once
        n_io = self.engine.num_io_tensors
        for i in range(n_io):
            name  = self.engine.get_tensor_name(i)
            mode  = self.engine.get_tensor_mode(name)
            dt    = self.engine.get_tensor_dtype(name)
            np_dt = trt_dtype_to_np(dt)

            if mode == trt.TensorIOMode.INPUT:
                self.input_name = name
                self.input_dtype = np_dt

                # Fix shape (your engine is static 1x3x640x640)
                # If your engine ever becomes dynamic, keep ctx.set_input_shape here.
                shape = tuple(self.engine.get_tensor_shape(name))
                self.ctx.set_input_shape(name, shape)
                shape = tuple(self.ctx.get_tensor_shape(name))

                self.input_shape = shape
                self.input_hw = (shape[3], shape[2])  # (W,H)
            else:
                shape = tuple(self.ctx.get_tensor_shape(name))

            nbytes = vol(shape) * np.dtype(np_dt).itemsize
            h_ptr = ck(cudart.cudaHostAlloc(nbytes, 0), f"cudaHostAlloc {name}")
            h_buf = (ctypes.c_uint8 * nbytes).from_address(int(h_ptr))
            h_arr = np.frombuffer(h_buf, dtype=np_dt).reshape(shape)

            d_ptr = ck(cudart.cudaMalloc(nbytes), f"cudaMalloc {name}")

            self.host[name] = h_arr
            self.dev[name]  = int(d_ptr)

            self.ctx.set_tensor_address(name, self.dev[name])

        if self.input_name is None:
            raise RuntimeError("No input tensor found in engine")

        # Precompute anchor centers for 640x640, strides 8/16/32, num_anchors=2
        self._feat_stride_fpn = [8, 16, 32]
        self._num_anchors = 2
        self.center_cache = {}  # keyed by (h,w,stride)

    def _get_centers(self, stride: int, input_h: int, input_w: int):
        h = input_h // stride
        w = input_w // stride
        key = (h, w, stride)
        if key in self.center_cache:
            return self.center_cache[key]

        # centers per location (h*w,2), scaled to pixel coords
        centers = np.stack(np.mgrid[:h, :w][::-1], axis=-1).astype(np.float32)  # (h,w,2) x,y
        centers = (centers * stride).reshape((-1, 2))  # (h*w,2)

        # SCRFD exported here uses 2 anchors per location -> duplicate centers
        if self._num_anchors > 1:
            centers = np.stack([centers] * self._num_anchors, axis=1).reshape((-1, 2))  # (h*w*2,2)

        self.center_cache[key] = centers
        return centers

    def infer(self, img_bgr_640):
        # preprocess into input host
        blob = make_blob(img_bgr_640, self.input_dtype, self.input_hw)
        if blob.shape != self.host[self.input_name].shape:
            raise RuntimeError(f"Blob shape {blob.shape} != engine input {self.host[self.input_name].shape}")
        np.copyto(self.host[self.input_name], blob)

        # H2D
        ck(cudart.cudaMemcpyAsync(
            self.dev[self.input_name],
            self.host[self.input_name].ctypes.data,
            self.host[self.input_name].nbytes,
            cudart.cudaMemcpyKind.cudaMemcpyHostToDevice,
            self.stream
        ), "H2D")

        ok = self.ctx.execute_async_v3(self.stream)
        if not ok:
            raise RuntimeError("execute_async_v3 failed")

        # D2H for all outputs
        for name, h in self.host.items():
            if name == self.input_name:
                continue
            ck(cudart.cudaMemcpyAsync(
                h.ctypes.data,
                self.dev[name],
                h.nbytes,
                cudart.cudaMemcpyKind.cudaMemcpyDeviceToHost,
                self.stream
            ), f"D2H {name}")

        ck(cudart.cudaStreamSynchronize(self.stream), "sync")

        # return a view dict (do not copy)
        return self.host

    def decode(self, outputs, max_num=1):
        # outputs are shaped like (1,K,1), (1,K,4), (1,K,10)
        input_h = self.input_shape[2]
        input_w = self.input_shape[3]

        all_scores = []
        all_bboxes = []
        all_kpss   = []

        for stride in self._feat_stride_fpn:
            s_key = f"score_{stride}"
            b_key = f"bbox_{stride}"
            k_key = f"kps_{stride}"

            scores = outputs[s_key][0, :, 0].astype(np.float32, copy=False)    # (K,)
            bbox_d = outputs[b_key][0, :, :].astype(np.float32, copy=False)    # (K,4)
            kps_d  = outputs[k_key][0, :, :].astype(np.float32, copy=False)    # (K,10)

            # distances are in "stride units" in SCRFD; engine already outputs in that space.
            bbox_d = bbox_d * float(stride)
            kps_d  = kps_d  * float(stride)

            centers = self._get_centers(stride, input_h, input_w)  # (K,2)

            # threshold
            keep = np.where(scores >= self.det_thresh)[0]
            if keep.size == 0:
                continue

            scores_k = scores[keep]
            bboxes_k = distance2bbox_np(centers[keep], bbox_d[keep])
            kpss_k   = distance2kps_np(centers[keep], kps_d[keep]).reshape((-1, 5, 2))

            all_scores.append(scores_k)
            all_bboxes.append(bboxes_k)
            all_kpss.append(kpss_k)

        if not all_scores:
            return np.zeros((0, 5), np.float32), None

        scores = np.concatenate(all_scores, axis=0)
        bboxes = np.concatenate(all_bboxes, axis=0)
        kpss   = np.concatenate(all_kpss, axis=0)

        dets = np.hstack([bboxes, scores[:, None]]).astype(np.float32, copy=False)
        order = dets[:, 4].argsort()[::-1]
        dets = dets[order]
        kpss = kpss[order]

        keep = nms_numpy(dets, self.nms_thresh)
        dets = dets[keep]
        kpss = kpss[keep]

        if max_num > 0 and dets.shape[0] > max_num:
            dets = dets[:max_num]
            kpss = kpss[:max_num]

        return dets, kpss

    def detect(self, img_bgr_640, max_num=1):
        outputs = self.infer(img_bgr_640)
        return self.decode(outputs, max_num=max_num)
