"""Cross-check the standalone reader with Python. Requires NumPy and Node.js."""
import json
import os
from pathlib import Path
import subprocess
import tempfile

for key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","VECLIB_MAXIMUM_THREADS","MKL_NUM_THREADS"):
    os.environ[key]="1"
import numpy as np
from fir_reader.inspect_map import window
from fir_review.rule import preserve


JS=r"""
const fs=require("node:fs"),vm=require("node:vm"),assert=require("node:assert/strict");
const text=fs.readFileSync("Strata.html","utf8");
for(const m of text.matchAll(/<script[^>]*>([^]*?)<\/script>/g))new vm.Script(m[1]);
const kernel=text.split('<script id="kernel">')[1].split('</script>')[0];
vm.runInThisContext(kernel);
const b=fs.readFileSync(process.argv[1]);
const {src,w,h}=parseArray(b.buffer.slice(b.byteOffset,b.byteOffset+b.byteLength));
const [x,y,side]=process.argv.slice(3).map(Number);
const data=boundedMap(src,w,h,x,y,Math.min(w-x,side),Math.min(h-y,side));
assert.equal(data.input[0],src[y*w+x]*256);
const q=quota(data.bounded,20);
const mass=data.bounded.reduce((n,x)=>n+selection(x,q),0);
assert.ok(Math.abs(mass-Math.floor(data.input.length*.2))<1e-5);
assert.deepEqual(changeQueue([5,5,5,5],[5,5,5,5],2,50),[]);
const swaps=changeQueue([8,1,5,3],[1,8,5,3],2,50);
assert.deepEqual(swaps.map(s=>[s.x,s.y,s.sign]),[[1,0,1],[0,0,-1]]);
assert.deepEqual(reviewQueue([5,5,5,5],[5,5,5,5],2,50,"ink"),[]);
assert.deepEqual(reviewQueue([8,1,5,3],[1,8,5,3],2,50,"ink").map(p=>p.x),[1]);
const copyA=data.input.slice(),copyB=data.bounded.slice();
const focus=reviewQueue(data.input,data.bounded,Math.min(w-x,side),20,"ink");
const qa=quota(data.input,20),qb=quota(data.bounded,20);
const seen=new Set(),width=Math.min(w-x,side),height=Math.min(h-y,side);
for(const p of focus){
  const k=p.y*width+p.x,key=[p.x>>5,p.y>>5].join();
  const increase=selection(data.bounded[k],qb)-selection(data.input[k],qa);
  assert.ok(increase>0 && p.sign===1 && !seen.has(key));seen.add(key);
  let count=0,sum=0;
  for(let r=Math.max(0,p.y-12);r<Math.min(height,p.y+13);r++)
    for(let c=Math.max(0,p.x-12);c<Math.min(width,p.x+13);c++)
      if(r*width+c!==k){count++;sum+=selection(data.input[r*width+c],qa)}
  assert.ok(Math.abs(p.rank-increase*sum/count)<1e-8);
}
assert.deepEqual(reviewQueue(data.input,data.bounded,width,20,"all"),changeQueue(data.input,data.bounded,width,20));
assert.deepEqual(data.input,copyA);assert.deepEqual(data.bounded,copyB);
assert.throws(()=>parseArray(new ArrayBuffer(9)));
fs.writeFileSync(process.argv[2], Buffer.from(data.bounded.buffer));
"""


def main():
    rng=np.random.default_rng(483)
    with tempfile.TemporaryDirectory() as temp:
        folder=Path(temp)
        src,out=folder/"src.npy",folder/"out.bin"
        total=0
        for a,y,x,n in [(rng.integers(0,256,(259,367),dtype="u1"),0,0,162),
                        (rng.integers(0,256,(473,519),dtype="u1"),113,97,193),
                        (np.full((43,129),255,dtype="u1"),5,117,64),
                        (np.zeros((16,19),dtype="u1"),0,0,32)]:
            np.save(src,a,allow_pickle=False)
            p=window(a,(y,x),n)
            ref=preserve(p["original"],p["along"])
            subprocess.run(["node","-e",JS,str(src),str(out),str(x),str(y),str(n)],check=True)
            actual=np.fromfile(out,"<u2").reshape(ref.shape)
            np.testing.assert_array_equal(actual,ref)
            total+=ref.size
        print("Browser kernel matches Python across",total,"scores including edges and partial tiles.")


if __name__=="__main__":
    main()
