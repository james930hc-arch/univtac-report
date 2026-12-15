import os, subprocess, time, glob, shutil

env = dict(os.environ)
env["DEBIAN_FRONTEND"] = "noninteractive"
env["PYTHONUNBUFFERED"] = "1"

REPO = "/content/UniVTAC"
SP = "/content/venv/lib/python3.10/site-packages"
PY = "/content/venv/bin/python"
PIP = "/content/venv/bin/pip"


def sh(c, tail=8, show=True):
    print("$ " + c[:200], flush=True)
    t = time.time()
    p = subprocess.Popen(c, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                         text=True, bufsize=1, env=env)
    lines = []
    for line in p.stdout:
        lines.append(line.rstrip())
    p.wait()
    if show:
        print("\n".join(lines[-tail:]), flush=True)
    print("  [%.0fs rc=%d]" % (time.time() - t, p.returncode), flush=True)
    return p.returncode


print("=== [1] apt", flush=True)
sh("apt-get update -qq 2>&1 | tail -2", 3)
sh("apt-get install -y -qq libglu1-mesa libglvnd0 libgl1 libglx-mesa0 libegl1 libegl-mesa0 libgbm1 "
   "libvulkan1 vulkan-tools libglib2.0-0 libsm6 libxext6 libxrender1 libxi6 libxt6 libgomp1 "
   "libxrandr2 libxcursor1 libxinerama1 libasound2t64 ffmpeg git-lfs 2>&1 | tail -4", 6)
sh("apt-get install -y -qq libnvidia-gl-580 2>&1 | tail -3", 5)

print("=== [2] repo clone + LFS", flush=True)
if not os.path.isdir(REPO + "/.git"):
    sh("git clone --depth 1 https://github.com/univtac/UniVTAC.git %s 2>&1 | tail -3" % REPO, 4)
sh("cd %s && git lfs install --local && git lfs pull 2>&1 | tail -3" % REPO, 4)
sh("cd %s && echo usd_total=$(find . -name '*.usd' | wc -l) pointers=$(find . -name '*.usd' -size -1k | wc -l)" % REPO, 3)

print("=== [3] venv", flush=True)
sh("python3 -m pip install -q uv 2>&1 | tail -2", 3)
if not os.path.exists(PY):
    sh("uv venv --python 3.10 --seed /content/venv 2>&1 | tail -3", 4)
sh(PY + " -V", 2)

print("=== [4] torch", flush=True)
sh(PIP + " install -q torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu124 2>&1 | tail -3", 5)

print("=== [5] isaacsim", flush=True)
sh(PIP + " install -q isaacsim==4.5.0 isaacsim-rl==4.5.0 isaacsim-replicator==4.5.0 "
   "isaacsim-extscache-physics==4.5.0 isaacsim-extscache-kit==4.5.0 isaacsim-extscache-kit-sdk==4.5.0 "
   "--extra-index-url https://pypi.nvidia.com 2>&1 | tail -4", 8)

print("=== [6] extras", flush=True)
sh(PIP + " install -q nest_asyncio ipython transforms3d imageio h5py tqdm pyyaml prettytable toml einops rich termcolor flatdict 2>&1 | tail -3", 5)
sh(PIP + " install -q warp-lang==1.0.0 2>&1 | tail -2", 4)
sh(PIP + " install -q torch_scatter==2.1.2 --find-links https://data.pyg.org/whl/torch-2.5.1+cu124.html 2>&1 | tail -3", 5)
sh(PIP + " install -q --no-deps trimesh meshio wildmeshing yourdfpy lxml six 2>&1 | tail -3", 5)
sh(PIP + " install -q numpy==1.26.4 'setuptools<80' scikit-image lazy-loader networkx tifffile 2>&1 | tail -3", 5)

print("=== [7] src path", flush=True)
paths = ["third_party/IsaacLab/source/isaaclab", "third_party/IsaacLab/source/isaaclab_assets",
         "third_party/IsaacLab/source/isaaclab_rl", "third_party/IsaacLab/source/isaaclab_tasks",
         "third_party/TacEx/source/tacex", "third_party/TacEx/source/tacex_assets",
         "third_party/TacEx/source/tacex_tasks", "third_party/TacEx/source/tacex_uipc",
         "third_party/curobo/src"]
open(SP + "/univtac_src.pth", "w").write("\n".join(REPO + "/" + p for p in paths) + "\n")
print("  pth written", flush=True)

print("=== [8] patches", flush=True)
sh("sed -i 's/state_dim: 8/state_dim: 9/' %s/policy/ACT/train_config_vision.yml %s/policy/ACT/train_config_freeze.yml" % (REPO, REPO), 3)
sh("sed -i 's/\\[\"joint\"\\]\\[:8\\]/[\"joint\"][:9]/' %s/policy/ACT/deploy_policy.py" % REPO, 3)
sh("grep -n 'state_dim' %s/policy/ACT/train_config_vision.yml %s/policy/ACT/train_config_freeze.yml" % (REPO, REPO), 4)
sh("grep -n 'joint' %s/policy/ACT/deploy_policy.py | tail -3" % REPO, 4)
pre = glob.glob(SP + "/isaacsim/extscache/omni.kit.pip_archive-*/pip_prebundle/typing_extensions.py")
if pre and os.path.getsize(pre[0]) < os.path.getsize(SP + "/typing_extensions.py"):
    shutil.copy2(SP + "/typing_extensions.py", pre[0])
    for pc in glob.glob(os.path.dirname(pre[0]) + "/__pycache__/typing_extensions*"):
        os.remove(pc)
    print("  typing_extensions patched", flush=True)

print("=== [9] verify", flush=True)
sh(PY + " -c \"import numpy,torch,trimesh,wildmeshing,yourdfpy,flatdict;print('numpy',numpy.__version__,'torch',torch.__version__)\" 2>&1 | tail -4", 4)
print("RB2_DONE", flush=True)