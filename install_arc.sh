conda create -n verl-agent python==3.12 -y
conda activate verl-agent

pip3 install vllm==0.11.0

pip3 install flash-attn、 --no-build-isolation --no-cache-dir
pip install -e .
pip3 install gymnasium==0.29.1
pip3 install stable-baselines3==2.6.0
pip install alfworld
pip install matplotlib
pip install gym==0.26.2
pip install gym_sokoban==0.0.6
pip install -r requirement_arc.txt