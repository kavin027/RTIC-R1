"""Self-contained checks. Run from the repository root with python -B."""
from score import coordinate, np, score


def line(q, a, b):
    direction=b-a
    length=direction@direction
    return a if length<=0 else a+np.clip((q-a)@direction/length,0,1)*direction


def independent_supports(q, x):
    """Direct coordinate version for generic, non-tied random inputs."""
    order=np.argsort(np.linalg.norm(x-q,axis=1),kind="stable")
    f=[order[0]]
    r=f.copy()
    zf=zr=x[order[0]]
    for _ in range(2):
        i=np.argmax((x-zf)@(q-zf))
        zf=line(q,zf,x[i])
        f.append(i)
        j=min((k for k in range(len(x)) if k not in r),
              key=lambda k:np.linalg.norm(q-line(q,zr,x[k])))
        zr=line(q,zr,x[j])
        r.append(j)
    return np.array([order[:3],f,r])


def tests():
    rng=np.random.default_rng(20261221)
    vectors=rng.standard_normal((45,15))
    vectors/=np.linalg.norm(vectors,axis=1)[:,None]
    x,q=vectors[:24],vectors[24:]
    cuts=np.array([0,10,24])
    for mic in (False,True):
        out=score(x,q,cuts,mic)
        for i,row in enumerate(q):
            for c,(a,b) in enumerate(zip(cuts,cuts[1:])):
                v=independent_supports(row,x[a:b])
                np.testing.assert_array_equal(v,out["vertices"][i,c])
        ref=coordinate(x,q,cuts,out["vertices"].astype(np.int64))
        np.testing.assert_allclose(ref,out["scores"],rtol=0,atol=1.e-12)
        np.testing.assert_array_equal(ref.argmin(1),out["pred"])
        assert (ref[:,:,2::3]<=np.minimum(ref[:,:,::3],ref[:,:,1::3])+1e-12).all()
        assert out["flags"][:,:,11:].sum()>0
    # Zero FW steps do not introduce an unused vertex. Include repeated points
    # as well as one- and two-record classes.
    x=np.eye(3)[[0,1,2,0,0,0,0,1,2]]
    for mic in (False,True):
        out=score(x,np.eye(3)[:1],[0,1,3,6,9],mic)
        np.testing.assert_array_equal(out["vertices"][0,3,1],[0,-1,-1])
        np.testing.assert_array_equal(out["pred"],np.zeros((1,9),int))
        assert (out["scores"][0,1]==1.5).all()
        assert (out["scores"][0,[0,2,3]]==0).all()
    print("PASS: direct-coordinate support selection, joint refit, subset scores and short supports.")


if __name__=="__main__":
    tests()
