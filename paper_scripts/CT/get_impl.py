###
# File that can be used to extract the reconstruction matrix
# from the ASTRA toolbox. (Needs a breakpoint in the ASTRA code)


import numpy as np
import odl

NUM_ANGLES = 1000
MIN_PT = [-0.13, -0.13]
MAX_PT = [0.13, 0.13]
IM_SHAPE = (1000, 1000)  # images will be scaled up from (362, 362)
RECO_IM_SHAPE = (362, 362)
reco_space = odl.uniform_discr(min_pt=MIN_PT, max_pt=MAX_PT, shape=RECO_IM_SHAPE, dtype=np.float32)
space = odl.uniform_discr(min_pt=MIN_PT, max_pt=MAX_PT, shape=IM_SHAPE, dtype=np.float64)

reco_geometry = odl.tomo.parallel_beam_geometry(reco_space, num_angles=NUM_ANGLES)
geometry = odl.tomo.parallel_beam_geometry(
    space, num_angles=NUM_ANGLES, det_shape=reco_geometry.detector.shape
)

IMPL = "astra_cpu"
reco_ray_trafo = odl.tomo.RayTransform(reco_space, reco_geometry, impl=IMPL)
ray_trafo = odl.tomo.RayTransform(space, geometry, impl=IMPL)

im = np.zeros([362, 362])
data = reco_ray_trafo(im).asarray()
