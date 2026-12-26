"""The display sampler rounds global XYZ before removing the CT crop origin."""
import numpy as np
import pytest
from qualified_reader import Qualified


def test_native_float32_position_and_signed_offset():
    center=np.array([4097.9,3072.,2755.],dtype=np.float32)
    normal=np.array([.6,.8,0.],dtype=np.float32)
    layers=np.zeros((9,1,1),dtype=np.uint8)
    layers[5,0,0]=2
    q=Qualified(layers,np.array([[4]],np.uint8),center[None,None],normal[None,None],
                np.array([2753,3068,4090]),(0,0,1,1))
    exact=(center+normal).astype(float)
    ideal=center.astype(float)+normal.astype(float)
    assert exact[0]==4098.5 and ideal[0]<exact[0]
    # Along x the source goes from 1 to 2. Ties-to-even gives 2 at native x.
    value,xyz=q.sample(0,0,1)
    assert value==np.rint(1+xyz[0]-4098)
    np.testing.assert_array_equal(xyz,exact)
    assert q.signed_offset(0,0,exact)==1
    assert q.signed_offset(0,0,ideal)==1
    with pytest.raises(ValueError):
        q.signed_offset(0,0,exact+[0.002,0,0])
