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

    Changes implemented:
      - Preprocess directly into pinned input buffer (no blobFromImage, no copyto)
      - Accept Mono8 (H,W) directly and replicate to 3 channels in NCHW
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
        self.input_shape = None  # (1,3,H,W)
        self.input_hw = None     # (W,H)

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

                # Static engine expected; keep set_input_shape for safety
                shape = tuple(self.engine.get_tensor_shape(name))
                self.ctx.set_input_shape(name, shape)
                shape = tuple(self.ctx.get_tensor_shape(name))

                self.input_shape = shape
                self.input_hw = (shape[3], shape[2])  # (W,H)
            else:
                shape = tuple(self.ctx.get_tensor_shape(name))

            nbytes = vol(shape) * np.dtype(np_dt).itemsize

            # Optional: WriteCombined for input (helps H2D in some cases)
            flags = 0
            if mode == trt.TensorIOMode.INPUT:
                try:
                    flags = int(cudart.cudaHostAllocWriteCombined)
                except Exception:
                    flags = 0

            h_ptr = ck(cudart.cudaHostAlloc(nbytes, flags), f"cudaHostAlloc {name}")
            h_buf = (ctypes.c_uint8 * nbytes).from_address(int(h_ptr))
            h_arr = np.frombuffer(h_buf, dtype=np_dt).reshape(shape)

            d_ptr = ck(cudart.cudaMalloc(nbytes), f"cudaMalloc {name}")

            self.host[name] = h_arr
            self.dev[name]  = int(d_ptr)

            self.ctx.set_tensor_address(name, self.dev[name])

        if self.input_name is None:
            raise RuntimeError("No input tensor found in engine")

        # ---- preprocess constants/buffers (allocate once) ----
        H = int(self.input_shape[2])
        W = int(self.input_shape[3])

        self._mean_f32  = np.float32(MEAN)
        self._scale_f32 = np.float32(1.0 / float(STD))

        # Scratch for gray -> normalized float32
        self._tmp_f32 = np.empty((H, W), dtype=np.float32)
        # ------------------------------------------------------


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

        centers = np.stack(np.mgrid[:h, :w][::-1], axis=-1).astype(np.float32)  # (h,w,2) x,y
        centers = (centers * stride).reshape((-1, 2))  # (h*w,2)

        if self._num_anchors > 1:
            centers = np.stack([centers] * self._num_anchors, axis=1).reshape((-1, 2))  # (h*w*2,2)

        self.center_cache[key] = centers
        return centers

    # -------- NEW: In-place preprocess into pinned input buffer --------
    def _preprocess_gray_inplace(self, mono8: np.ndarray, dst: np.ndarray):
        """
        Fast path:
        - compute (mono - MEAN)/STD once in float32 temp
        - cast+copy into dst float16/float32 channels
        """
        if mono8.dtype != np.uint8:
            mono8 = mono8.astype(np.uint8, copy=False)

        # tmp_f32 = (mono - MEAN) * (1/STD)
        np.subtract(mono8, self._mean_f32, out=self._tmp_f32, casting="unsafe")
        self._tmp_f32 *= self._scale_f32

        # replicate into 3 channels with casting once per channel
        np.copyto(dst[0, 0], self._tmp_f32, casting="unsafe")
        np.copyto(dst[0, 1], self._tmp_f32, casting="unsafe")
        np.copyto(dst[0, 2], self._tmp_f32, casting="unsafe")







    def _preprocess_bgr_inplace(self, bgr: np.ndarray, dst: np.ndarray):
        """
        bgr: (H,W,3) uint8
        dst: (1,3,H,W) float16/float32 (pinned)
        Equivalent to swapRB=True
        """
        if bgr.dtype != np.uint8:
            bgr = bgr.astype(np.uint8, copy=False)

        scale = 1.0 / float(STD)

        b = bgr[:, :, 0]
        g = bgr[:, :, 1]
        r = bgr[:, :, 2]

        np.subtract(r, MEAN, out=dst[0, 0], casting="unsafe"); dst[0, 0] *= scale
        np.subtract(g, MEAN, out=dst[0, 1], casting="unsafe"); dst[0, 1] *= scale
        np.subtract(b, MEAN, out=dst[0, 2], casting="unsafe"); dst[0, 2] *= scale

    def infer(self, img):
        """
        img may be:
          - Mono8: (H,W) uint8
          - BGR  : (H,W,3) uint8
        """
        dst = self.host[self.input_name]  # pinned (1,3,H,W)

        # Validate spatial shape matches engine
        H = self.input_shape[2]
        W = self.input_shape[3]
        #self._tmp_f32 = np.empty((H, W), dtype=np.float32)  # reused every frame
        #self._scale_f32 = np.float32(1.0 / float(STD))
        #self._mean_f32  = np.float32(MEAN)

        if img.ndim == 2:
            if img.shape != (H, W):
                raise RuntimeError(f"Mono shape {img.shape} != expected {(H, W)}")
            self._preprocess_gray_inplace(img, dst)
        else:
            if img.shape[:2] != (H, W) or img.shape[2] != 3:
                raise RuntimeError(f"BGR shape {img.shape} != expected {(H, W, 3)}")
            self._preprocess_bgr_inplace(img, dst)

        # H2D (from pinned)
        ck(cudart.cudaMemcpyAsync(
            self.dev[self.input_name],
            dst.ctypes.data,
            dst.nbytes,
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

            # Keep as-is (fp16 or fp32) for thresholding
            scores0 = outputs[s_key][0, :, 0]  # (K,)

            keep = np.where(scores0 >= self.det_thresh)[0]
            if keep.size == 0:
                continue

            # Convert only kept entries
            scores_k = scores0[keep].astype(np.float32, copy=False)

            bbox_d = outputs[b_key][0, keep, :].astype(np.float32, copy=False) * float(stride)  # (M,4)
            kps_d  = outputs[k_key][0, keep, :].astype(np.float32, copy=False) * float(stride)  # (M,10)

            centers_all = self._get_centers(stride, input_h, input_w)  # (K,2)
            centers = centers_all[keep]  # (M,2)

            bboxes_k = distance2bbox_np(centers, bbox_d)
            kpss_k   = distance2kps_np(centers, kps_d).reshape((-1, 5, 2))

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

    def detect(self, img, max_num=1):
        outputs = self.infer(img)
        return self.decode(outputs, max_num=max_num)
