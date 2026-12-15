import subprocess, os, yaml

def sh(c):
    q = subprocess.run(c, shell=True, capture_output=True, text=True)
    return (q.stdout or "") + (q.stderr or "")

B = "/content/UniVTAC/policy/ACT"
base = yaml.safe_load(open(os.path.join(B, "train_config_freeze.yml")))
c = dict(base)
c["num_steps"] = 8000
c["num_epochs"] = 8000
c["camera_names"] = ["cam_head"]
c["state_dim"] = 9
with open(os.path.join(B, "cfg_long.yml"), "w") as f:
    yaml.safe_dump(c, f, sort_keys=False, allow_unicode=True)
print("[cfg] cfg_long num_steps=%s tac=%s" % (c["num_steps"], c.get("tactile_names")))

SH = r'''#!/usr/bin/env bash
# 等所有评测结束，再做"更多数据 + 更多步数"的改善实验
while ! grep -q EVAL_ALL_DONE /content/evalall.log 2>/dev/null; do sleep 60; done
echo "EVAL_DONE_SEEN $(date +%T)"
cd /content/UniVTAC/policy/ACT || exit 1
export PATH=/content/venv/bin:$PATH
export PYTHONUNBUFFERED=1
echo "=== process_data 100 ==="
/content/venv/bin/python process_data.py insert_hole demo 100
echo "PD100_EXIT=$?"
echo "=== train cfg_long (demo-100, 8000 steps) ==="
/content/venv/bin/python imitate_episodes.py \
  --ckpt_dir act_ckpt/act-insert_hole/demo-100/cfg_long \
  --task_name sim-insert_hole-demo-100 \
  --config_path cfg_long.yml --seed 0 > /content/tr_demo-100_cfg_long.log 2>&1
echo "TRAIN_LONG_EXIT=$? $(date +%T)"
cd /content/UniVTAC || exit 1
export OMNI_KIT_ACCEPT_EULA=YES
export LD_LIBRARY_PATH=/usr/lib64-nvidia:/content/UniVTAC/third_party/TacEx/source/tacex_uipc/build/vcpkg_installed/x64-linux/lib
echo "=== eval cfg_long 20 ==="
TRAIN_CONFIG=cfg_long EP_NUM=100 /content/venv/bin/python scripts/eval_policy.py insert_hole demo policy/ACT/deploy.yml --total_num 20 > /content/ev_long.log 2>&1
echo "EV_LONG_EXIT=$? $(date +%T)"
grep -a "Success rate" /content/ev_long.log | tail -1
echo "IMPROVE_ALL_DONE $(date +%T)"
'''
open("/content/improve.sh", "w").write(SH)
os.chmod("/content/improve.sh", 0o755)
subprocess.Popen("nohup bash /content/improve.sh > /content/improve.log 2>&1 &",
                 shell=True, start_new_session=True)
print("IMPROVE_LAUNCHED")