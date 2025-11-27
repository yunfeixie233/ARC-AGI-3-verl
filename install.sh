conda create -n verl-agent python==3.12 -y
conda activate verl-agent

pip3 install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
pip3 install flash-attn==2.7.4.post1 --no-build-isolation

pip3 install -e .

pip3 install vllm==0.8.5
pip3 install ray==2.49.0
pip install gym==0.26.2
pip install gym_sokoban==0.0.6
pip install peft==0.17.1