"""Optional offline synthetic checks. Requires the two native CPU libraries."""
from __future__ import annotations

import itertools
import numpy as np

from native_strip import rectangle,raster_geometry
from native_window import largest_window,baseline
from qualified_window import sample_valid
from sparse_raster import corners
from geometry_consumer import raysets


def test_largest():
    for values in itertools.product((False,True),repeat=9):
        mask=np.array(values).reshape(3,3)
        want=max([0]+[(y2-y)*(x2-x) for y in range(3) for x in range(3)
                      for y2 in range(y+1,4) for x2 in range(x+1,4)
                      if mask[y:y2,x:x2].all()])
        actual=largest_window(mask)
        if want:
            y,x,h,w=actual
            assert mask[y:y+h,x:x+w].all() and h*w==want
        else:
            assert actual is None
        assert rectangle(mask)["area"]==want


def test_footprints():
    p=np.array([[[4.,4.,6.],[4.25,4.,6.],[4.25,4.25,6.],[4.25,4.25,6.25]]],"f4")
    n=np.zeros_like(p)
    n[...,2]=1
    valid=np.ones(p.shape[:2],bool)
    angles=np.arange(-4,5,dtype="f4")
    source=np.arange(16**3,dtype=np.uint16).reshape(16,16,16)
    origin=(0,0,0)
    unavailable=np.zeros_like(source,"u1")
    missing=unavailable.copy()
    missing[6,5,5]=1
    known,safe,byte=sample_valid(p,n,valid,source,missing,unavailable,origin,angles)
    assert known.all() and np.array_equal(safe,[[1,1,0,0]])
    assert np.array_equal(byte[:,0,0],source[2:11,4,4])
    # An unavailable block is separate from a known block with a missing CT tile.
    unavailable[6,4,5]=1
    known,safe,_=sample_valid(p,n,valid,source,missing,unavailable,origin,angles)
    assert np.array_equal(known,[[1,0,0,0]]) and np.array_equal(known,safe)
    single=p[:,:1]
    exact=corners(single,n[:,:1],valid[:,:1],angles,source.shape)
    assert np.array_equal(exact,np.array([[k,4,4] for k in range(2,11)]))
    assert len(corners(p,n,valid,angles,source.shape))==40


def test_flat():
    x,y=np.meshgrid(np.arange(6),np.arange(4))
    xyz=np.stack([x+2,y+3,x*0+7],axis=-1).astype("f4")
    offsets=np.arange(-4,5,dtype="f4")
    families,changes=raysets(xyz,[1.,1.],offsets,None)
    assert not changes["changed"]
    ox,oy=np.meshgrid(np.arange(-1,7),np.arange(-1,5))
    outer=np.stack([ox+2,oy+3,ox*0+7],axis=-1).astype("f4")
    reference,_=raysets(xyz,[1.,1.],offsets,(outer,np.array([1,1],"f4")))
    for mode in families:
        for a,b in zip(families[mode],reference[mode],strict=True):
            np.testing.assert_allclose(a,b,rtol=0,atol=1e-5)
    for p,n,ok in families.values():
        assert ok.sum()==15
        np.testing.assert_allclose(n[ok],np.broadcast_to([0.,0.,1.],(15,3)),atol=1e-5)
        vol=np.zeros((16,16,16),"u1")
        masked=np.zeros_like(vol)
        observed,full,ct=sample_valid(p,n,ok,vol,masked,masked,(0,0,0),offsets)
        assert np.array_equal(observed,ok) and np.array_equal(full,ok) and not ct.any()


if __name__=="__main__":
    test_largest()
    test_footprints()
    test_flat()
    print("Passed all 512 rectangle masks, missing-neighbor checks, exact corners and flat surfaces")
