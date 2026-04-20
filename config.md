# 1.创建Conda环境
```bash
conda create -n conrft python=3.10
```

# 2.下载Repo
```bash
git clone https://github.com/cccedric/conrft.git
```

# 3.配置Octo-vla环境
```bash
cd conrft
git clone git@github.com:cccedric/octo.git
cd octo
pip install -e .
pip install -r requirements.txt
```

# 4.安装serl_launcher环境
```bash
cd conrft/serl_launcher
pip install -e .
pip install -r requirements.txt
```

# 5. 安装serl_robot_infra环境
```bash
cd conrft/serl_robot_infra
pip install -e .
```

# 6. 安装其他依赖
```bash
cd conrft
pip install -r requirements.txt
```

# 7. Jax更新
```bash
# 如果更新后仍存在Jax运行问题，可以看一下conrft issue，有人好像提过，总之就是jax版本的问题。
pip install --upgrade "jax[cuda12]" -f https://storage.googleapis.com/jax-releases/jax_cuda_releases.html
```