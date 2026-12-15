#!/usr/bin/env bash
L=/content/deps.log
cd /content/UniVTAC/third_party || exit 1
echo "DEPS_START $(date)" > $L
git clone https://github.com/isaac-sim/IsaacLab.git IsaacLab >> $L 2>&1
echo "clone_il=$?" >> $L
git -C IsaacLab checkout 90b79bb2d44feb8d833f260f2bf37da3487180ba >> $L 2>&1
echo "co_il=$?" >> $L
git clone https://github.com/NVlabs/curobo.git curobo >> $L 2>&1
echo "clone_cu=$?" >> $L
git -C curobo checkout 0a50de1ba72db304195d59d9d0b1ed269696047f >> $L 2>&1
echo "co_cu=$?" >> $L
ls IsaacLab/source >> $L 2>&1
ls curobo/src >> $L 2>&1
du -sh IsaacLab curobo >> $L
/content/venv/bin/python -c "import isaaclab; print('isaaclab', isaaclab.__version__)" >> $L 2>&1
echo "imp_il=$?" >> $L
/content/venv/bin/python -c "import curobo; print('curobo ok')" >> $L 2>&1
echo "imp_cu=$?" >> $L
echo "DEPS_DONE $(date)" >> $L