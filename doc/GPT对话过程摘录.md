  第一，如果只做多个 prompt，不加约束，它们还是会塌缩。
  你之前的分析已经看到 MVTec-trained abnormal prompts pairwise mean 是 0.613，比 VisA-trained 的 0.524 更集中。说明它们并没有自然形成专家分工。

  所以必须加：

  - text-space diversity loss
  - score-space diversity loss
  - expert margin loss
  - hard normal suppression
  - router entropy / sharpness 约束

  这些约束是什么？text-space\score-space\expert margin是什么