"""Read-only NBT world settings audit. Not used by the teacher or policy."""
import gzip,struct,json,os
from pathlib import Path
from .record import H
from .live_io import write_json

def parse(data):
 pos=0
 def take(n):
  nonlocal pos
  b=data[pos:pos+n];pos+=n
  if len(b)!=n:raise ValueError('truncated NBT')
  return b
 def num(fmt):return struct.unpack('>'+fmt,take(struct.calcsize('>'+fmt)))[0]
 def string():return take(num('H')).decode('utf8')
 def value(tag):
  if tag in (1,2,3,4,5,6):return num({1:'b',2:'h',3:'i',4:'q',5:'f',6:'d'}[tag])
  if tag==7:return list(take(num('i')))
  if tag==8:return string()
  if tag==9:
   t=num('b');n=num('i');return [value(t) for _ in range(n)]
  if tag==10:
   result={}
   while True:
    t=num('b')
    if not t:return result
    name=string();result[name]=value(t)
  if tag in (11,12):return [num('i' if tag==11 else 'q') for _ in range(num('i'))]
  raise ValueError('unknown tag')
 tag=num('b');name=string();return value(tag)

def main(pid):
 root=Path(os.readlink('/proc/%d/cwd'%pid));paths=list(root.glob('saves/*/level.dat'))
 records=[];folder=H/'environment_diagnostic';folder.mkdir(exist_ok=True)
 for i,p in enumerate(paths):
  raw=p.read_bytes();(folder/('world_%d_level.dat'%i)).write_bytes(raw)
  data=parse(gzip.decompress(raw)).get('Data',{})
  records.append(dict(source=str(p),settings={k:data.get(k) for k in ('Difficulty','GameType','hardcore','GameRules','Time','DayTime','RandomSeed')},
                      player={k:data.get('Player',{}).get(k) for k in ('foodLevel','foodSaturationLevel','foodExhaustionLevel','Health')}))
 write_json(folder/'world_settings.json',records);print(json.dumps(records))
if __name__=='__main__':
 import sys;main(int(sys.argv[1]))
