#!/bin/bash
set -eu -o pipefail
# Run from checkout root in Ubuntu 24.04. Reuse only project Python/JDK read-only.
rt=${MC_RUNTIME:-$HOME/.local/share/mc-lwy}
tag=agent2-minerl:phase3
if ! docker image inspect "$tag" >/dev/null 2>&1; then
  (cd /; tar -cf - bin lib lib64 usr/bin/{bash,sh,dash,env,cat,dirname,rm,mkdir,touch,sed,grep,awk,mawk,head,tail,uname,ls,cp,chmod,readlink,which,ps,sleep,find,xvfb-run,xauth,Xvfb,xkbcomp,mktemp,cut,tr,expr,sort,date,hostname,id,od,timeout} \
    etc/alternatives/{awk,which} etc/{fonts,ld.so.cache,nsswitch.conf,os-release} usr/lib/os-release usr/lib/x86_64-linux-gnu usr/lib64 usr/share/{X11,fonts,fontconfig,glvnd} var/lib/xkb) | docker import - "$tag"
fi
exec docker run --init --rm --network none --tmpfs /tmp:exec,mode=1777,size=4g -v /usr/bin:/usr/bin:ro --tmpfs /project/logs:mode=1777 --shm-size 1g --user "$(id -u):$(id -g)" \
  -v "$rt/py38:/opt/py38:ro" -v "$rt/jdk8:/opt/jdk8:ro" -v "$PWD:/project" -w /project \
  -e JAVA_HOME=/opt/jdk8 -e HOME=/tmp -e LIBGL_ALWAYS_SOFTWARE=1 -e LP_NUM_THREADS=2 -e JAVA_TOOL_OPTIONS=-XX:ActiveProcessorCount=4 \
  -e PATH=/opt/py38/bin:/opt/jdk8/bin:/usr/bin:/bin -e PYTHONDONTWRITEBYTECODE=1 \
  "$tag" /bin/bash -c 'mkdir -p /tmp/.X11-unix; exec xvfb-run -a -s "-screen 0 1024x768x24" "$@"' _ "$@"
