cd /home/data/models/ldy/6_AnomalyCLIP

  # 1. 如果你不需要保留 AnomalyCLIP 原仓库的独立历史，先去掉它里面的 .git
  rm -rf AnomalyCLIP/.git

  # 2. 初始化外层仓库
  git init

  # 3. 先加一个最基本的忽略规则
  printf ".codex\n**/__pycache__/\n*.pyc\n" > .gitignore

  # 如果你不想把实验结果和权重也传上去，再加这两行
  printf "AnomalyCLIP/results/\nAnomalyCLIP/checkpoints/\n" >> .gitignore

  # 4. 提交
  git add .
  git commit -m "Initial commit"

  # 撤销到工作区
  git reset --hard HEAD~1


  # 5. 绑定你自己的 GitHub 仓库
  git branch -M main
  git remote add origin git@github.com:<你的用户名>/<你的仓库名>.git
 git remote add origin git@github.com:WILL-yy/AD-CLIP.git
  # 6. 推送
  git push -u origin main