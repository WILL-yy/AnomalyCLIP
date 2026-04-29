CARPRT: CLASS-AWARE ZERO-SHOTPROMPT REWEIGHTING FORBLACK-BOX VISION-LANGUAGE MODELS

Keywords: Prompt Weighting, Prompt Ensembling, Pre-trained Models, Vision-Language Models
Abstract:
Pre-trained vision-language models (VLMs) enable zero-shot image classification by computing the similarity score between an image and textual descriptions, typically formed by inserting a class label (e.g., "cat") into a prompt (e.g., "a photo of a"). Since the score for a given image-class pair is sensitive to the choice of prompt, existing studies ensemble multiple prompts using a weighting vector to aggregate scores across different prompts. Yet, in current strategies, the weighting vector assigned to each prompt is shared across all classes, implicitly assuming that prompts are conditionally independent of classes, which often does not hold in practice, as a prompt like "an aerial view of" might be apt for "airport" but ill-suited for "apple". To address this, we propose class-aware zero-shot prompt reweighting (CARPRT). This scoring scheme adjusts the weighting vector for each class label by capturing the class-specific relevance of different prompts in a training-free manner. For each class label and every available prompt, we quantify their class-specific relevance by averaging image–text relevance scores over images predicted to that class under the given prompt. These estimates are then normalized to derive class-specific weights. Evaluations on standard image classification benchmarks show that CARPRT outperforms existing class-independent reweighting methods, confirming that modeling prompt-class dependencies is crucial for effective zero-shot prediction and even broader VLM-based application settings that rely on prompt ensembling. Our code is available at https://github.com/tmlr-group/CARPRT.

这篇论文的核心就是想了一个聪明的办法，让 AI 在不认识一个新东西的情况下，也能更准确认出它，而且这个办法不需要花大价钱重新训练 AI。

故事的主角：视觉语言模型（VLM）

这篇论文讨论的 AI，主要是像 CLIP 这样的“视觉语言模型”（VLM）。你可以把它想象成一个超级厉害的“看图识字”专家。

	•	它同时学了两种语言：一种是图片（视觉），一种是文字（语言）。

	•	它能把图片和文字都翻译成一种共同的“暗号”（专业上叫“特征向量”）。

	•	当你给它一张图和一句话（比如“这是一只猫”），它就会去判断，这张图和这句话的“暗号”是不是很接近。越接近，就说明这张图里越有可能是猫。

故事的难题：用一套话问遍天下？No！

以前，人们让 VLM 去认一个新东西（比如“虎斑猫”），通常用的方法很直接：设计几个固定的问句，比如“一张虎斑猫的照片”、“一只虎斑猫”等等。这就像是向它提了几个问题。

	•	问题在哪：这些固定的问句，对每个类别都一视同仁。但语言是很微妙的，“一张照片”可能更适合描述某个物体的全貌，而“一只动物”可能更适合描述它的动态。

	•	直觉：我们人类会根据不同的东西，选择不同的描述方式。比如介绍一个人，你可能会说“这是我的朋友，他很幽默”，但介绍一幅画，你会说“这幅画的笔触很细腻”。你不会用同一种方式介绍所有东西。

论文的绝招：类别感知（Class-Aware）

这篇论文的核心创新点，就是提出了“类别感知”这个想法。简单说，就是让 AI 能够“看人下菜碟”，针对不同的类别，用不同的方法去提问。

它把之前的“通用问句”升级成了“私人定制”的问题套餐。比如，认“虎斑猫”时，多听听关于“毛色纹理”的描述；认“短跑运动员”时，多问问关于“爆发力”的问题。

具体怎么做的？——“对症下药”的三步法

整个过程就像一个聪明的侦探，在不被允许进入案发现场（黑箱模型）的情况下，通过外部观察来破案。

	•	第一步：火力侦察（Score Calculation）
首先，侦探（这篇论文的方法）把所有可能的问句（提示词）和目标图像都拿去问 AI（黑箱模型），得到一个初始的“嫌疑分数”。

	•	第二步：论功行赏（Weight Calculation）
接着，侦探不满足于初步印象。他通过分析大量没有标准答案的图像，发现了一些规律。比如，描述“毛色”的问句在区分“虎斑猫”和“橘猫”时总是很有效，那它就应该得到更高的权重；而描述“生活环境”的问句总是带来干扰，权重就应该降低。这个过程，就是为每一个类别（比如“虎斑猫”）量身定制一套专属的“问句权重”。
这就像一个委员会投票，但这次不再是每人一票，而是根据每个人的专业能力分配不同的票数。

	•	第三步：综合判断（Inference）
最后，侦探用这套“定制权重”去重新评估所有问句的答案，得到一个最终的、更精准的判断。

论文的牛在哪？

	•	黑箱友好：整个过程只需要看 AI 的最终输出结果，不需要知道 AI 内部复杂的计算过程，也完全不用修改 AI 本身。

	•	零成本：不需要额外的标注数据，也不需要重新训练，省时省钱。

	•	效果拔群：尤其是在一些细分类任务上，比如区分不同品种的猫，效果提升很明显。

所以，这篇论文的核心就是：它没有去改造那个复杂的 AI 黑箱，而是通过更聪明的外部“提问策略”，让黑箱变得更聪明了。这就像一个顶尖的面试官，懂得如何通过精准的追问，让一个不善言辞的候选人展现出真正的实力。

# 迁移到工业异常检测

## 方向一：“产品语义感知 + 正常性校准的 prompt 重加权”
Existing zero-shot industrial anomaly detection methods often ensemble multiple normality/abnormality prompts with globally shared weights. However, the effectiveness of an anomaly descriptor is product-dependent: prompts that are discriminative for texture-dominant objects may be unreliable for structured manufactured parts, and vice versa. This suggests that prompt weights should not be universally shared across products. Unlike zero-shot classification, industrial anomaly detection lacks stable defect categories for class-aware reweighting. To address this, we propose to estimate product-specific prompt reliability through normality calibration on unlabeled target images, and use the resulting product-aware weights to aggregate normal and abnormal prompts for both image-level detection and pixel-level localization.

## 当前待办（2026-04-28）
五、如果落到你现在的方法上，最自然的改法是什么？

我觉得你现在最自然的路线是这条：

路线 A：多 abnormal prompt bank + test-time reliability weighting

核心观点：

训练阶段学一组 object-agnostic abnormal prompts
不强行压缩成单一异常方向
测试阶段针对 target class / target dataset 做无标签 reliability 估计
选最可靠的 abnormal prototype 或做加权融合

这条路的优点是：

还属于零样本
和你现在的分析框架完全对上
能直接解释 source bias 和 prompt collapse


路线 B：从“异常语义建模”切到“正常性校准”

也就是你之前提过的 few-shot / normality calibration 那条路。

核心观点：

异常不稳定
正常更稳定
所以用少量正常样本去校准 normal prototype / normal region
abnormal 只作为辅助方向

这条路往往更符合工业现实，而且更容易做出稳定提升