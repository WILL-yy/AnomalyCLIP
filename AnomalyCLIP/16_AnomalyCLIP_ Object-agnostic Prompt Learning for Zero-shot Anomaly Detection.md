Qihang Zhou1 , Guansong Pang2∗\\ast, Yu Tian3, Shibo He1†\\dagger, Jiming Chen1†\\dagger  
1Zhejiang University  2 Singapore Management University  3Harvard University  
1 {zqhang, s18he, cjm}@zju.edu.cn  2gspang@smu.edu.sg    
3ytian11@meei.harvard.edu

###### Abstract

Zero-shot anomaly detection (ZSAD) requires detection models trained using auxiliary data to detect anomalies without any training sample in a target dataset. It is a crucial task when training data is not accessible due to various concerns, _e.g._, data privacy, yet it is challenging since the models need to generalize to anomalies across different domains where the appearance of foreground objects, abnormal regions, and background features, such as defects/tumors on different products/organs, can vary significantly. Recently large pre-trained vision-language models (VLMs), such as CLIP, have demonstrated strong zero-shot recognition ability in various vision tasks, including anomaly detection. However, their ZSAD performance is weak since the VLMs focus more on modeling the class semantics of the foreground objects rather than the abnormality/normality in the images. In this paper we introduce a novel approach, namely AnomalyCLIP, to adapt CLIP for accurate ZSAD across different domains. The key insight of AnomalyCLIP is to learn object-agnostic text prompts that capture generic normality and abnormality in an image regardless of its foreground objects. This allows our model to focus on the abnormal image regions rather than the object semantics, enabling generalized normality and abnormality recognition on diverse types of objects. Large-scale experiments on 17 real-world anomaly detection datasets show that AnomalyCLIP achieves superior zero-shot performance of detecting and segmenting anomalies in datasets of highly diverse class semantics from various defect inspection and medical imaging domains. Code will be made available at [https://github.com/zqhang/AnomalyCLIP](https://github.com/zqhang/AnomalyCLIP).

1 Introduction
--------------

Anomaly detection (AD) has been widely applied in various applications, such as industrial defect inspection (bergmann2019mvtec; xie2023pushing; roth2022towards; huang2022registration; mou2022rgi; chen2022deep; bergmann2020uninformed; pang2021explainable; reiss2023mean; you2022unified; liznerski2020explainable; ding2022catching; 9940966; cao2023anomaly) and medical image analysis (pang2021explainable; qin2022medical; liu2023clip; ding2022catching; tian2021constrained; tian2023self; fernando2021deep). Existing AD approaches typically assume that training examples in a target application domain are available for learning the detection models (pang2021deep; ruff2021unifying). However, this assumption may not hold in various scenarios, such as i) when accessing training data violates data privacy policies (_e.g._, to protect the sensitive information of patients), or ii) when the target domain does not have relevant training data (_e.g._, inspecting defects in a manufacturing line of new products). Zero-shot anomaly detection (ZSAD) is an emerging task for AD in such scenarios, to which the aforementioned AD approaches are not viable, as it requires detection models to detect anomalies without any training sample in a target dataset. Since anomalies from different application scenarios typically have substantial variations in their visual appearance, foreground objects, and background features, _e.g._, defects on the surface of one product vs. that on the other products, lesions/tumors on different organs, or industrial defects vs. tumors/lesions in medical images, detection models with strong generalization ability w.r.t. such variations are needed for accurate ZSAD. Recently large pre-trained vision-language models (VLMs) (radford2021learning; kirillov2023segment) have demonstrated strong zero-shot recognition ability in various vision tasks, including anomaly detection (jeong2023winclip). Particularly, being pre-trained using millions/billions of image-text pairs, CLIP (radford2021learning) has been applied to empower various downstream tasks (zhou2022learning; rao2022denseclip; khattak2023maple; sain2023clip) with its strong generalization capability. WinCLIP (jeong2023winclip) is a seminal work in the ZSAD line, which designs a large number of artificial text prompts to exploit the CLIP’s generalizability for ZSAD. However, the VLMs such as CLIP are primarily trained to align with the class semantics of foreground objects rather than the abnormality/normality in the images, and as a result, their generalization in understanding the visual abnormality/normality is restricted, leading to weak ZSAD performance. Further, the current prompting approaches, using either manually defined text prompts (jeong2023winclip) or learnable prompts (sun2022dualcoop; zhou2022conditional), often result in prompt embeddings that opt for global features for effective object semantic alignment (zhong2022regionclip; wu2023aligning), failing to capture the abnormality that often manifests in fine-grained, local features, as shown in Fig. [1d](https://arxiv.org/html/2310.18961v12#S1.F1.sf4 "In Figure 1 ‣ 1 Introduction ‣ AnomalyCLIP: Object-agnostic Prompt Learning for Zero-shot Anomaly Detection") and Fig. [1e](https://arxiv.org/html/2310.18961v12#S1.F1.sf5 "In Figure 1 ‣ 1 Introduction ‣ AnomalyCLIP: Object-agnostic Prompt Learning for Zero-shot Anomaly Detection"). In this paper we introduce a novel approach, namely AnomalyCLIP, to adapt CLIP for accurate ZSAD across different domains. AnomalyCLIP aims to learn object-agnostic text prompts that capture generic normality and abnormality in an image regardless of its foreground objects. It first devises a simple yet universally-effective learnable prompt template for the two general classes – normality and abnormality – and then utilizes both image-level and pixel-level loss functions to learn the generic normality and abnormality globally and locally in our prompt embeddings using auxiliary data. This allows our model to focus on the abnormal image regions rather the object semantics, enabling remarkable zero-shot capability of recognizing the abnormality that has similar abnormal patterns to those in auxiliary data. As shown in Fig. [1a](https://arxiv.org/html/2310.18961v12#S1.F1.sf1 "In Figure 1 ‣ 1 Introduction ‣ AnomalyCLIP: Object-agnostic Prompt Learning for Zero-shot Anomaly Detection") and Fig. [1b](https://arxiv.org/html/2310.18961v12#S1.F1.sf2 "In Figure 1 ‣ 1 Introduction ‣ AnomalyCLIP: Object-agnostic Prompt Learning for Zero-shot Anomaly Detection"), the foreground object semantics can be completely different in the fine-tuning auxiliary data and target data, but the anomaly patterns remain similar, _e.g._, scratches on metal nuts and plates, the misplacement of transistors and PCB, tumors/lesions on various organ surfaces, etc. Text prompt embeddings in CLIP fail to generalize across different domains, as illustrated in Fig. [1c](https://arxiv.org/html/2310.18961v12#S1.F1.sf3 "In Figure 1 ‣ 1 Introduction ‣ AnomalyCLIP: Object-agnostic Prompt Learning for Zero-shot Anomaly Detection"), but object-agnostic prompt embeddings learned by AnomalyCLIP can effectively generalize to recognize the abnormality across different domain images in Fig. [1f](https://arxiv.org/html/2310.18961v12#S1.F1.sf6 "In Figure 1 ‣ 1 Introduction ‣ AnomalyCLIP: Object-agnostic Prompt Learning for Zero-shot Anomaly Detection").

![](https://arxiv.org/html/2310.18961v12/x1.png)

(a)

![](https://arxiv.org/html/2310.18961v12/x2.png)

(b)

![](https://arxiv.org/html/2310.18961v12/x3.png)

(c)

![](https://arxiv.org/html/2310.18961v12/x4.png)

(d)

![](https://arxiv.org/html/2310.18961v12/x5.png)

(e)

![](https://arxiv.org/html/2310.18961v12/x6.png)

(f)

Figure 1: Comparison of ZSAD results on (b) test data using (c) original text prompts in CLIP (radford2021learning), (d) tailored text prompts for AD in WinCLIP (jeong2023winclip), (e) learnable text prompts for general vision tasks in CoOp (zhou2022conditional), and (f) object-agnostic text prompts in our AnomalyCLIP. (a) presents a set of auxiliary data we can use to learn the text prompts. The results are obtained by measuring the similarity between text prompt embeddings and image embeddings. The ground-truth anomaly regions are circled in red in (a) and (b). (c), (d), and (e) suffer from poor generalization across different domains, while our AnomalyCLIP in (f) can well generalize to anomalies in diverse types of objects from different domains.

In summary, this paper makes the following main contributions.

*   •
    
    We reveal for the first time that learning object-agnostic text prompts of normality and abnormality is a simple yet effective approach for accurate ZSAD. Compared to current text prompting approaches that are primarily designed for object semantic alignment (jeong2023winclip; zhou2022learning), our text prompt embeddings model semantics of generic abnormality and normality, allowing object-agnostic, generalized ZSAD performance.
    
*   •
    
    We then introduce a novel ZSAD approach, called AnomalyCLIP, in which we utilize an object-agnostic prompt template and a glocal abnormality loss function (i.e., a combination of global and local loss functions) to learn the generic abnormality and normality prompts using auxiliary data. In doing so, AnomalyCLIP largely simplifies the prompt design and can effectively apply to different domains without requiring any change on its learned two prompts, contrasting to existing methods like WinCLIP whose effectiveness relies heavily on extensive engineering on hundreds of manually defined prompts.
    
*   •
    
    Comprehensive experiments on 17 datasets from various industrial and medical domains demonstrate that AnomalyCLIP achieves superior ZSAD performance of detecting and segmenting anomalies in datasets of highly diverse class semantics from defect inspection and medical imaging domains.
    

2 Preliminary
-------------

CLIP consists of a text encoder and visual encoder denoted as T​(⋅)T(\\cdot) and F​(⋅)F(\\cdot), respectively. Both encoders are mainstream multi-layer networks such as ViT (dosovitskiy2020image; vaswani2017attention). Using text prompts is a typical way to achieve the embeddings of different classes for zero-shot recognition. Particularly, a text prompt template 𝔾{\\mathbb{G}} with the class name cc can be passed through T​(⋅)T(\\cdot) to obtain its corresponding textual embedding gc∈ℝDg_{c}\\in\\mathbb{R}^{D}. The text prompt template commonly used in CLIP looks like `A photo of a [cls]`, where `[cls]` represents the target class name. Then F​(⋅)F(\\cdot) encodes an image xix_{i} to derive visual representations, where the class token fi∈ℝDf_{i}\\in\\mathbb{R}^{D} is treated as its visual embedding (global visual embedding), and patch tokens fim∈ℝH×W×Df_{i}^{m}\\in\\mathbb{R}^{H\\times W\\times D} are referred to as local visual embeddings. CLIP performs zero-shot recognition by measuring the similarity between textual and visual embeddings. In specific, given a target class set 𝒞\\mathcal{C} and an image xix_{i}, CLIP predicts the probability of xix_{i} belonging to cc as follows:

|  | p​(y=c|xi)=P​(gc,fi)=exp(<gc,fi>/τ)∑c∈𝒞exp(<gc,fi>)/τ),p(y=c|x_{i})=P(g_{c},f_{i})={\\frac{exp(<g_{c},f_{i}>/\\tau)}{\\sum_{c\\in\\mathcal{C}}exp(<g_{c},f_{i}>)/\\tau)}}, |  | (1) |

where τ\\tau is a temperature hyperparameter, and the operator <⋅,⋅><\\cdot,\\cdot> represents the computation of cosine similarity. Unlike many vision tasks that involve many objects and use the name of the objects as the class name `[cls]`, we posit that performing ZSAD tasks using CLIP should be object-agnostic, so we propose to design two classes of text prompts (_i.e._, normality and abnormality) and compute the possibility of these two classes according to Eq. [1](https://arxiv.org/html/2310.18961v12#S2.E1 "In 2 Preliminary ‣ AnomalyCLIP: Object-agnostic Prompt Learning for Zero-shot Anomaly Detection"). We denote the probability of being abnormal P​(ga,fi)P(g_{a},f_{i}) as the anomaly score. The computation is extended from global visual embeddings to local visual embeddings to derive the corresponding segmentation maps Sn∈ℝH×WS_{n}\\in\\mathbb{R}^{H\\times W} and Sa∈ℝH×WS_{a}\\in\\mathbb{R}^{H\\times W}, where each entry (j,k)(j,k) are computed as P​(gn,fim​(j,k))P(g_{n},f^{m(j,k)}_{i}) and P​(ga,fim​(j,k))P(g_{a},f^{m(j,k)}_{i}).

![](https://arxiv.org/html/2310.18961v12/x7.png)

Figure 2: Overview of AnomalyCLIP. To adapt CLIP to ZSAD, AnomalyCLIP introduces object-agnostic text prompt templates to capture generic normality and abnormality regardless of the object semantics. Then, we introduce glocal context optimization to incorporate global and fine-grained anomaly semantics into object-agnostic text prompt learning. Finally, textual prompt tuning and DPAM are used to enable the prompt learning in the textual and local visual spaces of CLIP.

3 AnomalyCLIP: object-agnostic prompt learning
----------------------------------------------

### 3.1 Approach overview

In this paper, we propose AnomalyCLIP to adapt CLIP to ZSAD via object-agnostic prompt learning. As shown in Fig. [2](https://arxiv.org/html/2310.18961v12#S2.F2 "Figure 2 ‣ 2 Preliminary ‣ AnomalyCLIP: Object-agnostic Prompt Learning for Zero-shot Anomaly Detection"), AnomalyCLIP first introduces object-agnostic text prompt templates, where we design two generic object-agnostic text prompt templates of gng_{n} and gag_{a} to learn generalized embedding for the normality and abnormality classes, respectively (see Sec. [3.2](https://arxiv.org/html/2310.18961v12#S3.SS2 "3.2 Object-agnostic text prompt design ‣ 3 AnomalyCLIP: object-agnostic prompt learning ‣ AnomalyCLIP: Object-agnostic Prompt Learning for Zero-shot Anomaly Detection")). To learn such generic text prompt templates, we introduce global and local context optimization to incorporate global and fine-grained anomaly semantics into object-agnostic textual embedding learning. In addition, textual prompt tuning and DPAM are used to support the learning in the textual and local visual spaces of CLIP. Finally, we could integrate the multiple intermediate layers to provide more local visual details 111Although we use only the top feature map of visual encoder in the code implementation, AnomalyCLIP is capable of incorporating multiple intermediate feature maps.. During training, all modules are jointly optimized by the combination of global and local context optimization. During inference, we quantify the misalignment of textual and global/local visual embeddings to obtain the anomaly score and anomaly score map, respectively (see Sec. [3.3](https://arxiv.org/html/2310.18961v12#S3.SS3 "3.3 Learning generic abnormality and normality prompts ‣ 3 AnomalyCLIP: object-agnostic prompt learning ‣ AnomalyCLIP: Object-agnostic Prompt Learning for Zero-shot Anomaly Detection")).

### 3.2 Object-agnostic text prompt design

Commonly used text prompt templates in CLIP, like `A photo of a [cls]`, primarily focus on object semantics. Consequently, they fail to generate textual embeddings that capture anomaly and normal semantics to query corresponding visual embeddings. To support the learning of anomaly-discriminative textual embeddings, we aim to incorporate prior anomaly semantics into text prompt templates. A trivial solution is to design the templates with specific anomaly types, such as `A photo of a [cls] with scratches` However, the pattern of anomaly is typically unknown and diverse, so it is practically difficult to list all possible anomaly types. Therefore, it is important to define text prompt templates with generic anomaly semantics. For this purpose, we can adopt the text `damaged [cls]` to cover comprehensive anomaly semantics, facilitating the detection of diverse defects such as scratches and holes. Nevertheless, utilizing such text prompt templates poses challenges in generating generic anomaly-discriminating textual embeddings. This is because CLIP’s original pre-training focuses on aligning with object semantics instead of the abnormality and normality within images. To address this limitation, we can introduce learnable text prompt templates and tune the prompts using auxiliary AD-relevant data. During the fine-tuning process, these learnable templates can incorporate both broad and detailed anomaly semantics, resulting in textual embeddings that are more discriminative between normality and abnormality. This helps avoid the need for manually defined text prompt templates that require extensive engineering (jeong2023winclip). These text prompts are referred to as object-aware text prompt templates and defined as follows:

|  | gn\\displaystyle g_{n} | =\[V1\]​\[V2\]​…​\[VE\]​\[c​l​s\]\\displaystyle=\[V_{1}\]\[V_{2}\]\\dots\[V_{E}\]\[cls\] |  |
|  | ga\\displaystyle g_{a} | =\[W1\]​\[W2\]​…​\[WE\]​\[d​a​m​a​g​e​d\]​\[c​l​s\],\\displaystyle=\[W_{1}\]\[W_{2}\]\\dots\[W_{E}\]\[damaged\]\[cls\], |  |

where \[V\]i\[V\]_{i} and \[W\]i\[W\]_{i} (i∈1,…,Ei\\in{1,\\dots,E}) are learnable word embeddings in normality and abnormality text prompt templates, respectively.

ZSAD tasks require models to detect anomalies in previously unseen target datasets. These datasets often exhibit significant variations in object semantics among different objects, like various defects on one product vs. another, or discrepancies between industrial defects and medical imaging tumors. However, despite these substantial differences in object semantics, the underlying anomaly patterns could be similar. For instance, anomalies like scratches on metal nuts and plates, or the misplacement of transistors and PCB, as well as tumors on the surface of various organs, can share similar anomaly patterns. We hypothesize that the key of accurate ZSAD is to identify these generic anomaly patterns regardless of the varying semantics of different objects. Therefore, the inclusion of object semantics in object-aware text prompt templates is often unnecessary for ZSAD. It can even hinder the detection of anomalies in classes that have not been seen during the learning process. More importantly, excluding the object semantics from text prompt templates allows learnable text prompt templates to focus on capturing the characteristics of anomalies themselves, rather than the objects. Motivated by this, we introduce object-agnostic prompt learning, with the aim to capture generic normality and abnormality within images regardless of the object semantics. Different from object-aware text prompt templates, as shown below, the object-agnostic text prompt templates replace the class name in gng_{n} and gag_{a} with `object`, blocking out the class semantics of objects:

|  | gn\\displaystyle g_{n} | =\[V1\]​\[V2\]​…​\[VE\]​\[o​b​j​e​c​t\]\\displaystyle=\[V_{1}\]\[V_{2}\]\\dots\[V_{E}\]\[object\] |  |
|  | ga\\displaystyle g_{a} | =\[W1\]​\[W2\]​…​\[WE\]​\[d​a​m​a​g​e​d\]​\[o​b​j​e​c​t\].\\displaystyle=\[W_{1}\]\[W_{2}\]\\dots\[W_{E}\]\[damaged\]\[object\]. |  |

This design empowers the object-agnostic text prompt template to learn the shared patterns of different anomalies. As a result, the generated textual embeddings are more generic and capable of identifying anomalies across diverse objects and different domains. Further, this prompt design is versatile and can be applied to different target domains without any modification, _e.g._, requiring no knowledge about the object name or anomaly types in a target dataset.

### 3.3 Learning generic abnormality and normality prompts

##### Glocal context optimization

To effectively learn the object-agnostic text prompts, we devise a joint optimization approach that enables the normality and abnormality prompt learning from both global and local perspectives, namely global and local context optimization. The global context optimization aims to enforce that our object-agnostic textual embeddings are matched with the global visual embeddings of images of diverse objects. This helps effectively capture the normal/abnormal semantics from a global feature perspective. The local context optimization is introduced to enable object-agnostic text prompts to concentrate on fine-grained, local abnormal regions from MM intermediate layers of the visual encoder, in addition to the global normal/abnormal features. Formally, let ℳ\\mathcal{M} be the set of intermediate layers used (_i.e._, M=|ℳ|M=|\\mathcal{M}|), our text prompts are learned by minimizing the following glocal loss function:

|  | Lt​o​t​a​l=Lg​l​o​b​a​l+λ​∑Ml∈ℳLl​o​c​a​lMl,\\displaystyle L_{total}=L_{global}+\\lambda\\textstyle\\sum_{M_{l}\\in\\mathcal{M}}L_{local}^{M_{l}}, |  | (2) |

where λ\\lambda is a hyperparameter to balance the global and local losses. Lg​l​o​b​a​lL_{global} is a cross-entropy loss that matches the cosine similarity between the object-agnostic textual embeddings and visual embeddings of normal/abnormal images from auxiliary data. Let S∈ℝHi​m​a​g​e×Wi​m​a​g​eS\\in\\mathbb{R}^{H_{image}\\times W_{image}} be the ground-truth segmentation mask, with Sj​k=1S_{jk}=1 if the pixel is as an anomaly and Sj​k=0S_{jk}=0 otherwise, then we have

|  | Sn,Ml(j,k)=P​(gn,fi,Mlm​(j,k)),Sa,Ml(j,k)=P​(ga,fi,Mlm​(j,k)),where​j∈\[1,H\],k∈\[1,W\]\\displaystyle\\color\[rgb\]{0,0,0}S^{(j,k)}_{n,M_{l}}=P(g_{n},f^{m(j,k)}_{i,M_{l}}),\\kern 5.0pt\\color\[rgb\]{0,0,0}S^{(j,k)}_{a,M_{l}}=\\textstyle P(g_{a},f^{m(j,k)}_{i,M_{l}}),\\kern 5.0pt\\text{where}\\kern 5.0ptj\\in\[1,H\],k\\in\[1,W\] |  |
|  | Ll​o​c​a​l=F​o​c​a​l​(U​p​(\[Sn,Ml,Sa,Ml\]),S)+D​i​c​e​(U​p​(Sn,Ml),I−S)+D​i​c​e​(U​p​(Sa,Ml),S),\\displaystyle L_{local}=Focal(Up(\[S_{n,M_{l}},S_{a,M_{l}}\]),S)+Dice(Up(S_{n,M_{l}}),I-S)+Dice(Up(S_{a,M_{l}}),S), |  |

where F​o​c​a​l​(⋅,⋅)Focal(\\cdot,\\cdot) and D​i​c​e​(⋅,⋅)Dice(\\cdot,\\cdot) denote a focal loss (lin2017focal) and a Dice loss (li2019dice) respectively. The operators U​p​(⋅)Up(\\cdot) and \[⋅,⋅\]\[\\cdot,\\cdot\] represent the unsampling and concatenation along with the channel, and II represents the full-one matrix. Since the anomalous regions are typically smaller than the normal ones, we use focal loss to address the imbalance problem. Furthermore, to ensure that the model establishes an accurate decision boundary, we employ the Dice loss to measure the overlaps between the predicted segmentation U​p​(Sn,Ml)Up(S_{n,M_{l}})/U​p​(Sa,Ml)Up(S_{a,M_{l}}) and the ground truth mask.

##### Refinement of the textual space

To facilitate the learning of a more discriminative textual space via Eq. [2](https://arxiv.org/html/2310.18961v12#S3.E2 "In Glocal context optimization ‣ 3.3 Learning generic abnormality and normality prompts ‣ 3 AnomalyCLIP: object-agnostic prompt learning ‣ AnomalyCLIP: Object-agnostic Prompt Learning for Zero-shot Anomaly Detection"), inspired by jia2022visual and khattak2023maple, we introduce randomly initialized learnable token embeddings in the text encoder to refine the textual space for its adaptation to AD. To control the degree of refinement in the textual space, we choose to replace the prefix part of the original token embeddings with learnable token embeddings in the text encoder, from the bottom (the second layer) to the top. In particular, we denote the token embeddings of the learnable text prompt as tm={tm1,tm2,…,tmP}t_{m}=\\{t^{1}_{m},t^{2}_{m},\\dots,t^{P}_{m}\\}, which we denote as tm=tmi|1Pt_{m}=t^{i}_{m}|_{1}^{P} and mm represents the layer index of the text encoder. We introduce additional multi-layer trainable tokens qm=qmi|1Q={qm1,qm2,…,qmQ}q_{m}=q^{i}_{m}|_{1}^{Q}=\\{q^{1}_{m},q^{2}_{m},\\dots,q^{Q}_{m}\\}, Q<PQ<P. To adapt the original textual representations of layer mm, we replace tmi|1Qt^{i}_{m}|_{1}^{Q} with qmq_{m}, thus deriving the new token embeddings tm′=\[qmi|1Q,tmi|Q+1P\]={qm1,qm2,…,qmQ,tmQ+1,…,tmP}t^{\\prime}_{m}=\[q^{i}_{m}|_{1}^{Q},t^{i}_{m}|_{Q+1}^{P}\]=\\{q^{1}_{m},q^{2}_{m},\\dots,q^{Q}_{m},t^{Q+1}_{m},\\dots,t^{P}_{m}\\}. Then, tm′t^{\\prime}_{m} is forwarded into TmT_{m} to obtain tm+1=\[rm+1i|1Q,tm+1i|Q+1P\]={rm+11,rm+12,…,rm+1Q,tm+1Q+1,…,tm+1P}t_{m+1}=\[r^{i}_{m+1}|_{1}^{Q},t^{i}_{m+1}|_{Q+1}^{P}\]=\\{r^{1}_{m+1},r^{2}_{m+1},\\dots,r^{Q}_{m+1},t^{Q+1}_{m+1},\\dots,t^{P}_{m+1}\\}. To provide layer-wise adaptation, we discard the obtained rm+1i|1Qr^{i}_{m+1}|_{1}^{Q} and initialize new learnable token embeddings qm+1i|1Qq^{i}_{m+1}|_{1}^{Q}. Through the concatenation operation, we obtain tm+1′=\[qm+1i|1Q,tm+1i|Q+1P\]t^{\\prime}_{m+1}=\[q^{i}_{m+1}|_{1}^{Q},t^{i}_{m+1}|_{Q+1}^{P}\], which further refines the textual representations of layer m+1m+1. We repeat this operation until we reach the designated layer M′M^{\\prime}. This procedure is given by:

|  | t2\\displaystyle t_{2} | =T1​(t1)\\displaystyle=T_{1}(t_{1}) |  |
|  |  | …\\displaystyle\\ldots |  |
|  | \[rm+1i|1Q,tm+1i|Q+1P\]\\displaystyle\[r^{i}_{m+1}|_{1}^{Q},t^{i}_{m+1}|_{Q+1}^{P}\] | =Tm​(\[qmi|1Q,tmi|Q+1P\])\\displaystyle=T_{m}(\[q^{i}_{m}|_{1}^{Q},t^{i}_{m}|_{Q+1}^{P}\]) |  |
|  | \[rm+2i|1Q,tm+2i|Q+1P\]\\displaystyle\[r^{i}_{m+2}|_{1}^{Q},t^{i}_{m+2}|_{Q+1}^{P}\] | =Tm+1​(\[qm+1i|1Q,tm+1i|Q+1P\])\\displaystyle=T_{m+1}(\[q^{i}_{m+1}|_{1}^{Q},t^{i}_{m+1}|_{Q+1}^{P}\]) |  | (3) |
|  |  | …\\displaystyle\\ldots |  |
|  | tM′+1\\displaystyle t_{M^{\\prime}+1} | =TM′​(\[rM′i|1Q,tM′i|Q+1P\]),\\displaystyle=T_{M^{\\prime}}(\[r^{i}_{M^{\\prime}}|_{1}^{Q},t^{i}_{M^{\\prime}}|_{Q+1}^{P}\]), |  |

where the operator \[⋅,⋅\]\[\\cdot,\\cdot\] represents the concatenation along the channel.

##### Refinement of the local visual space

![](https://arxiv.org/html/2310.18961v12/x8.png)

(a) Input

![](https://arxiv.org/html/2310.18961v12/x9.png)

(b) Q-K attention

![](https://arxiv.org/html/2310.18961v12/x10.png)

(c) Q-Q attention

![](https://arxiv.org/html/2310.18961v12/x11.png)

(d) K-K attention

![](https://arxiv.org/html/2310.18961v12/x12.png)

(e) V-V attention

Figure 3: DPAM visualization.

Since the visual encoder of CLIP is originally pre-trained to align global object semantics, the contrastive loss used in CLIP makes the visual encoder produce a representative global embedding for class recognition. Through the self-attention mechanism, the attention map in the visual encoder focuses on the specific tokens highlighted within the red rectangle in Fig [3b](https://arxiv.org/html/2310.18961v12#S3.F3.sf2 "In Figure 3 ‣ Refinement of the local visual space ‣ 3.3 Learning generic abnormality and normality prompts ‣ 3 AnomalyCLIP: object-agnostic prompt learning ‣ AnomalyCLIP: Object-agnostic Prompt Learning for Zero-shot Anomaly Detection"). Although these tokens may contribute to global object recognition, they disrupt the local visual semantics, which directly hinders the effective learning of the fine-grained abnormality in our object-agnostic text prompts (li2023clip). We found empirically that a diagonally prominent attention map helps reduce the disturbance from other tokens, leading to improved local visual semantics. Therefore, we propose a mechanism called Diagonally Prominent Attention Map to refine the local visual space, with the visual encoder kept frozen during training. To this end, we replace the original QQ-KK attention in the visual encoder with diagonally prominent attention, such as QQ-QQ, KK-KK, and VV-VV self-attention schemes. As demonstrated in Fig.[3c](https://arxiv.org/html/2310.18961v12#S3.F3.sf3 "In Figure 3 ‣ Refinement of the local visual space ‣ 3.3 Learning generic abnormality and normality prompts ‣ 3 AnomalyCLIP: object-agnostic prompt learning ‣ AnomalyCLIP: Object-agnostic Prompt Learning for Zero-shot Anomaly Detection"), Fig.[3d](https://arxiv.org/html/2310.18961v12#S3.F3.sf4 "In Figure 3 ‣ Refinement of the local visual space ‣ 3.3 Learning generic abnormality and normality prompts ‣ 3 AnomalyCLIP: object-agnostic prompt learning ‣ AnomalyCLIP: Object-agnostic Prompt Learning for Zero-shot Anomaly Detection"), and Fig. [3e](https://arxiv.org/html/2310.18961v12#S3.F3.sf5 "In Figure 3 ‣ Refinement of the local visual space ‣ 3.3 Learning generic abnormality and normality prompts ‣ 3 AnomalyCLIP: object-agnostic prompt learning ‣ AnomalyCLIP: Object-agnostic Prompt Learning for Zero-shot Anomaly Detection"), the refined DPAM attention maps are more diagonally prominent, resulting in substantially improved segmentation maps in both original CLIP and our AnomalyCLIP. Compared to CLIP that is based on global features and manually defined text prompts, the text prompts learned by AnomalyCLIP are more fine-grained, enabling substantially more accurate alignment between the normality/abnormality prompt embeddings and the local visual embeddings across four different self-attention schemes. This, in turn, allows AnomalyCLIP to generate accurate SnS_{n} and SaS_{a} for the joint optimization in Eq. [2](https://arxiv.org/html/2310.18961v12#S3.E2 "In Glocal context optimization ‣ 3.3 Learning generic abnormality and normality prompts ‣ 3 AnomalyCLIP: object-agnostic prompt learning ‣ AnomalyCLIP: Object-agnostic Prompt Learning for Zero-shot Anomaly Detection"). Unless otherwise specified, AnomalyCLIP utilizes VV-VV self-attention due to its superior overall performance. The performance of different self-attention mechanisms is analyzed in Sec. [D](https://arxiv.org/html/2310.18961v12#A4 "Appendix D Additional results and ablations ‣ AnomalyCLIP: Object-agnostic Prompt Learning for Zero-shot Anomaly Detection"). We also provide a detailed explanation about DPAM in Appendix [C](https://arxiv.org/html/2310.18961v12#A3 "Appendix C Detailed Analysis of DPAM ‣ AnomalyCLIP: Object-agnostic Prompt Learning for Zero-shot Anomaly Detection").

##### Training and Inference

During training, AnomalyCLIP minimizes the loss in Eq. [2](https://arxiv.org/html/2310.18961v12#S3.E2 "In Glocal context optimization ‣ 3.3 Learning generic abnormality and normality prompts ‣ 3 AnomalyCLIP: object-agnostic prompt learning ‣ AnomalyCLIP: Object-agnostic Prompt Learning for Zero-shot Anomaly Detection") using an auxiliary AD-related dataset. As for inference, given a test image xix_{i}, we use the similarity score P​(ga,fi)P(g_{a},f_{i}) as the image-level anomaly score, with the anomaly score leaning toward one when the anomaly textual embedding gag_{a} is aligned with global visual embedding fif_{i}. For pixel-wise predictions, we merge the segmentation Sn,MlS_{n,M_{l}} and Sa,MlS_{a,M_{l}} of all selected intermediate layers, followed by an interpolation and smoothing operation. Formally, our anomaly score map M​a​p∈ℝHi​m​a​g​e×Wi​m​a​g​eMap\\in\\mathbb{R}^{H_{image}\\times W_{image}} is computed as M​a​p=Gσ​(∑Ml∈ℳ(12​(I−U​p​(Sn,Ml))+12​U​p​(Sa,Ml)))Map=G_{\\sigma}(\\sum_{M_{l}\\in\\mathcal{M}}(\\frac{1}{2}(I-Up(S_{n,M_{l}}))+\\frac{1}{2}Up(S_{a,M_{l}}))), where GσG_{\\sigma} represents a Gaussian filter, and σ\\sigma controls smoothing.

4 Experiments
-------------

### 4.1 Experiment setup

##### Datasets and Evaluation Metrics

We conducted extensive experiments on 17 publicly available datasets, covering various industrial inspection scenarios and medical imaging domains (including photography, endoscopy, and radiology) to evaluate the performance of AnomalyCLIP. In industrial inspection, we consider MVTec AD (bergmann2019mvtec), VisA (zou2022spot), MPDD (jezek2021deep), BTAD (mishra2021vt), SDD (tabernik2020segmentation), DAGM (wieler2007weakly), and DTD-Synthetic (aota2023zero). In medical imaging, we consider skin cancer detection dataset ISIC (gutman2016skin), colon polyp detection datasets CVC-ClinicDB (bernal2015wm), CVC-ColonDB (tajbakhsh2015automated), Kvasir (jha2020kvasir), and Endo (hicks2021endotect), thyroid nodule detection dataset TN3k (gong2021multi), brain tumor detection datasets HeadCT (salehi2021multiresolution), BrainMRI (salehi2021multiresolution), Br35H (br35h), and COVID-19 detection dataset COVID-19 (9144185; rahman2021exploring). The SOTA competing methods include CLIP (radford2021learning), CLIP-AC (radford2021learning), WinCLIP (jeong2023winclip), VAND (chen2023zero), and CoOp (zhou2022learning). We provide more details about the methods and data pre-processing in Appendix [A](https://arxiv.org/html/2310.18961v12#A1 "Appendix A Implementation details and baselines ‣ AnomalyCLIP: Object-agnostic Prompt Learning for Zero-shot Anomaly Detection"). The anomaly detection performance is evaluated using the Area Under the Receiver Operating Characteristic Curve (AUROC). Additionally, average precision (AP) for anomaly detection and AUPRO (bergmann2020uninformed) for anomaly segmentation are also used to provide more in-depth analysis of the performance.

##### Implementation details

We use the publicly available CLIP model222https://github.com/mlfoundations/open_clip (`VIT-L/14@336px`) as our backbone. Model parameters of CLIP are all frozen. The length of learnable word embeddings EE is set to 12. The learnable token embeddings are attached to the first 9 layers of the text encoder for refining the textual space, and λ\\lambda is set to 4. We use the top feature map as local visual details for anomaly segmentation. Then, we fine-tune AnomalyCLIP using the test data on MVTec AD and evaluate the ZSAD performance on other datasets. As for MVTec AD, we fine-tune AomalyCLIP on the test data of VisA. We report dataset-level results, which are averaged across their respective sub-datasets. All experiments are conducted in PyTorch-2.0.0 with a single NVIDIA RTX 3090 24GB GPU. More details can be found in Appendix [A](https://arxiv.org/html/2310.18961v12#A1 "Appendix A Implementation details and baselines ‣ AnomalyCLIP: Object-agnostic Prompt Learning for Zero-shot Anomaly Detection").

Table 1: ZSAD performance comparison on industrial domain. The best performance is highlighted in red, and the second-best is highlighted in blue. † denotes results taken from original papers.

| Task | Category | Datasets | |𝒞||\\mathcal{C}| | CLIP | CLIP-AC | WinCLIP | VAND | CoOp | AnomalyCLIP |
| Image-level (AUROC, AP) | Obj &texture | MVTec AD | 15 | (74.1, 87.6) | (71.5, 86.4) | (91.8, 96.5)† | (86.1, 93.5)† | (88.8, 94.8) | (91.5, 96.2) |
| Obj | VisA | 12 | (66.4, 71.5) | (65.0, 70.1) | (78.1, 81.2)† | (78.0, 81.4)† | (62.8, 68.1) | (82.1, 85.4) |
| MPDD | 6 | (54.3, 65.4) | (56.2, 66.0) | (63.6, 69.9) | (73.0, 80.2) | (55.1, 64.2) | (77.0, 82.0) |
| BTAD | 3 | (34.5, 52.5) | (51.0, 62.1) | (68.2, 70.9) | (73.6, 68.6) | (66.8, 77.4) | (88.3, 87.3) |
| SDD | 1 | (65.7, 45.2) | (65.2, 45.7) | (84.3, 77.4) | (79.8, 71.4) | (74.9, 65.1) | (84.7, 80.0) |
| Texture | DAGM | 10 | (79.6, 59.0) | (82.5, 63.7) | (91.8, 79.5) | (94.4, 83.8) | (87.5, 74.6) | (97.5, 92.3) |
| DTD-Synthetic | 12 | (71.6, 85.7) | (66.8, 83.2) | (93.2, 92.6) | (86.4, 95.0) | (-, -) | (93.5, 97.0) |
| Pixel-level (AUROC, PRO) | Obj &texture | MVTec AD | 15 | (38.4, 11.3) | (38.2, 11.6) | (85.1, 64.6)† | (87.6, 44.0)† | (33.3, 6.7) | (91.1, 81.4) |
| Obj | VisA | 12 | (46.6, 14.8) | (47.8, 17.3) | (79.6, 56.8)† | (94.2, 86.8)† | (24.2, 3.8) | (95.5, 87.0) |
| MPDD | 6 | (62.1, 33.0) | (58.7, 29.1) | (76.4, 48.9) | (94.1, 83.2) | (15.4, 2.3) | (96.5, 88.7) |
| BTAD | 3 | (30.6, 4.4) | (32.8, 8.3) | (72.7, 27.3) | (60.8, 25.0) | (28.6, 3.8) | (94.2, 74.8) |
| SDD | 1 | (39.0, 8.9) | (32.5, 5.8) | (68.8, 24.2) | (79.8, 65.1) | (28.9, 7.1) | (90.6, 67.8) |
| Texture | DAGM | 10 | (28.2, 2.9) | (32.7, 4.8) | (87.6, 65.7) | (82.4, 66.2) | (17.5, 2.1) | (95.6, 91.0) |
| DTD-Synthetic | 12 | (33.9, 12.5) | (23.7, 5.5) | (83.9, 57.8) | (95.3, 86.9) | (-, -) | (97.9, 92.3) |

Table 2: ZSAD performance comparison on medical domain. The best performance is highlighted in red, and the second-best is highlighted in blue. Note that the image-level medical AD datasets do not contain segmentation ground truth, so the pixel-level medical AD datasets are different from the image-level datasets.

| Task | Category | Datasets | |𝒞||\\mathcal{C}| | CLIP | CLIP-AC | WinCLIP | VAND | CoOp | AnomalyCLIP |
| Image-level (AUROC, AP) | Brain | HeadCT | 1 | (56.5, 58.4) | (60.0, 60.7) | (81.8, 80.2) | (89.1, 89.4) | (78.4, 78.8) | (93.4, 91.6) |
| BrainMRI | 1 | (73.9, 81.7) | (80.6, 86.4) | (86.6, 91.5) | (89.3, 90.9) | (61.3, 44.9) | (90.3, 92.2) |
| Br35H | 1 | (78.4, 78.8) | (82.7, 81.3) | (80.5, 82.2) | (93.1, 92.9) | (86.0, 87.5) | (94.6, 94.7) |
| Chest | COVID-19 | 1 | (73.7, 42.4) | (75.0, 45.9) | (66.4, 42.9) | (15.5, 8.5) | (25.3, 9.2) | (80.1, 58.7) |
| Pixel-level (AUROC, PRO) | Skin | ISIC | 1 | (33.1, 5.8) | (36.0, 7.7) | (83.3, 55.1) | (89.4, 77.2) | (51.7, 15.9) | (89.7, 78.4) |
| Colon | CVC-ColonDB | 1 | (49.5, 15.8) | (49.5, 11.5) | (70.3,32.5) | (78.4, 64.6) | (40.5, 2.6) | (81.9, 71.3) |
| CVC-ClinicDB | 1 | (47.5, 18.9) | (48.5, 12.6) | (51.2,13.8) | (80.5, 60.7) | (34.8, 2.4) | (82.9, 67.8) |
| Kvasir | 1 | (44.6, 17.7) | (45.0, 16.8) | (69.7, 24.5) | (75.0, 36.2) | (44.1, 3.5) | (78.9, 45.6) |
| Endo | 1 | (45.2, 15.9) | (46.6, 12.6) | (68.2, 28.3) | (81.9, 54.9) | (40.6, 3.9) | (84.1, 63.6) |
| Thyroid | TN3K | 1 | (42.3, 7.3) | (35.6, 5.2) | (70.7, 39.8) | (73.6, 37.8) | (34.0, 9.5) | (81.5, 50.4) |

### 4.2 Main results

##### ZSAD performance on diverse industrial inspection domains

Table [1](https://arxiv.org/html/2310.18961v12#S4.T1 "Table 1 ‣ Implementation details ‣ 4.1 Experiment setup ‣ 4 Experiments ‣ AnomalyCLIP: Object-agnostic Prompt Learning for Zero-shot Anomaly Detection") shows the ZSAD results of AnomalyCLIP with five competing methods over seven industrial defect datasets of very different foreground objects, background, and/or anomaly types. AnomalyCLIP achieves superior ZSAD performance across the datasets, substantially outperforming the other five methods in most datasets. The weak performance of CLIP and CLIP-AC can be attributed to CLIP’s original pre-training, which focuses on aligning object semantics rather than anomaly semantics. By using manually defined text prompts, WinCLIP and VAND achieve better results. Alternatively, CoOp adopts learnable prompts to learn the global anomaly semantics. However, those prompts focus on the global feature and ignore the fine-grained local anomaly semantics, leading to their poor performance on anomaly segmentation. To adapt CLIP to ZSAD, AnomalyCLIP learns object-agnostic text prompts to focus on learning the generic abnormality/normality using global and local context optimization, enabling the modeling of both global and local abnormality/normality. Our resulting prompts can also generalize to different datasets from various domains. To provide more intuitive results, we visualize the anomaly segmentation results of AnomalyCLIP, VAND, and WinCLIP across different datasets in Fig. [4](https://arxiv.org/html/2310.18961v12#S4.F4.1 "Figure 4 ‣ Can we obtain better ZSAD performance if fine-tuned using medical image data? ‣ 4.2 Main results ‣ 4 Experiments ‣ AnomalyCLIP: Object-agnostic Prompt Learning for Zero-shot Anomaly Detection"). Compared to VAND and WinCLIP, AnomalyCLIP can perform much more accurate segmentation for the defects from different industrial inspection domains.

##### Generalization from defect datasets to diverse medical domain datasets

To evaluate the generalization ability of our model, we further examine the ZSAD performance of AnomalyCLIP on 10 medical image datasets of different organs across different imaging devices. Table [2](https://arxiv.org/html/2310.18961v12#S4.T2 "Table 2 ‣ Implementation details ‣ 4.1 Experiment setup ‣ 4 Experiments ‣ AnomalyCLIP: Object-agnostic Prompt Learning for Zero-shot Anomaly Detection") shows the results, where learning-based methods, including AnomalyCLIP, VAND and CoOp, are all tuned using MVTec AD data. It is remarkable that methods like AnomalyCLIP and VAND obtain promising ZSAD performance on various medical image datasets, even though they are tuned using a defect detection dataset. Among all these methods, AnomalyCLIP is the best performer due to its strong generalization brought by object-agnostic prompt learning. As illustrated in Fig. [4](https://arxiv.org/html/2310.18961v12#S4.F4.1 "Figure 4 ‣ Can we obtain better ZSAD performance if fine-tuned using medical image data? ‣ 4.2 Main results ‣ 4 Experiments ‣ AnomalyCLIP: Object-agnostic Prompt Learning for Zero-shot Anomaly Detection"), AnomalyCLIP can accurately detect various types of anomalies in diverse medical images, such as skin cancer regions in photography images, colon polyps in endoscopy images, thyroid nodules in ultrasound images, and brain tumors in MRI images, having substantially better performance in locating the abnormal lesion/tumor regions than the other two methods WinCLIP and VAND. This again demonstrates the superior ZSAD performance of AnomalyCLIP in datasets of highly diverse object semantics from medical imaging domains.

##### Can we obtain better ZSAD performance if fine-tuned using medical image data?

Comparing the promising performance in industrial datasets, AnomalyCLIP presents a relatively low performance in medical datasets. This is partly due to the impact of auxiliary data used in our prompt learning. So, then we examine whether the ZSAD performance on medical images can be improved if the prompt learning is trained on an auxiliary medical dataset. One challenge is that there are no available large 2D medical datasets that include both image-level and pixel-level annotations for our training. To address this issue, we create such a dataset based on ColonDB (More details see Appendix [A](https://arxiv.org/html/2310.18961v12#A1 "Appendix A Implementation details and baselines ‣ AnomalyCLIP: Object-agnostic Prompt Learning for Zero-shot Anomaly Detection")), and then optimize the prompts in AnomalyCLIP and VAND using this dataset and evaluate their performance on the medical image datasets. The results are presented in Table [4](https://arxiv.org/html/2310.18961v12#S4.F4.1 "Figure 4 ‣ Can we obtain better ZSAD performance if fine-tuned using medical image data? ‣ 4.2 Main results ‣ 4 Experiments ‣ AnomalyCLIP: Object-agnostic Prompt Learning for Zero-shot Anomaly Detection"). AnomalyCLIP and VAND largely improve their detection and segmentation performance compared to that fine-tuned on MVTec AD, especially for the colon polyp-related datasets such as CVC-ClincDB, Kvasir, and Endo (note that these datasets are all from different domains compared to the fine-tuning ColonDB dataset). AnomalyCLIP also exhibits performance improvement in detecting brain tumors in datasets such as HeadCT, BrainMRI, and Br35H. This is attributed to the visual similarities between colon polyps and brain tumors. Conversely, the symptom of the colon polyp differs significantly from that of diseased skin or chest, leading to performance degradation in ISIC and COVID-19. Overall, compared to VAND, AnomalyCLIP performs consistently better across all datasets of anomaly detection and segmentation.

![](https://arxiv.org/html/2310.18961v12/x13.png)

Figure 4: Segmentation visualization.

\\captionof

tableZSAD performance on medical images when fine-tuned by medical image datasets. Category Datasets VAND AnomalyCLIP Classification Brain HeadCT (89.1, 89.4) (93.5, 95.1) BrainMRI (89.3, 90.9) (95.5, 97.2) Br35H (93.1, 92.9) (97.9, 98.0) Chest COVID-19 (15.5, 8.5) (70.9, 33.7) Segmentation Skin ISIC (58.8, 31.2) (83.0, 63.8) Colon CVC-ClinicDB (89.4, 82.3) (92.4, 82.9) Kvasir (87.6, 39.3) (92.5, 61.5) Endo (88.5, 81.9) (93.2, 84.8) Thyroid TN3K (60.5, 16.8) (79.2, 47.0)

![](https://arxiv.org/html/2310.18961v12/x14.png)

Figure 5: Performance gain of using object-agnostic prompts compared to object-aware prompts.

##### Object-agnostic vs. object-aware prompt learning

To study the effectiveness of object-agnostic prompt learning in AnomalyCLIP, we compare AnomalyCLIP with its variant that uses an object-aware prompt template. The performance gain of AnomalyCLIP to its object-aware prompt learning variant is shown in Fig. [5](https://arxiv.org/html/2310.18961v12#S4.F5 "Figure 5 ‣ Can we obtain better ZSAD performance if fine-tuned using medical image data? ‣ 4.2 Main results ‣ 4 Experiments ‣ AnomalyCLIP: Object-agnostic Prompt Learning for Zero-shot Anomaly Detection"), where positive values indicate our object-agnostic prompt templates are better than the object-aware one. It is clear that our object-agnostic prompt learning performs much better than, or on par with, the object-aware version in both image-level and pixel-level anomaly detection. This indicates that having object-agnostic prompts helps better learn the generic abnormality and normality in images, as the object semantics are often not helpful, or can even become noisy features, for the ZSAD task.

### 4.3 Ablation study

##### Module ablation

We first validate the effectiveness of different high-level modules of our AnomalyCLIP, including DPAM (T1T_{1}), object-agnostic text prompts (T2T_{2}), and added learnable tokens in text encoders (T3T_{3}). As shown in Table [4.3](https://arxiv.org/html/2310.18961v12#S4.SS3.SSS0.Px1 "Module ablation ‣ 4.3 Ablation study ‣ 4 Experiments ‣ AnomalyCLIP: Object-agnostic Prompt Learning for Zero-shot Anomaly Detection"), each module contributes to the remarkable performance of AnomalyCLIP. DPAM improves the segmentation performance by enhancing local visual semantics (T1T_{1}). Object-agnostic text prompts focus on the abnormality/normality within images instead of the object semantics, allowing AnomalyCLIP to detect anomalies in diverse unseen objects. Therefore, introducing object-agnostic text prompts (T2T_{2}) significantly improves AnomalyCLIP. Furthermore, text prompt tuning (T3T_{3}) also brings performance improvement via the refinement of original textual space.

\\captionof

tableModule ablation.

| Module | MVTec AD | VisA |
| Pixel-level | Image-level | Pixel-level | Image-level |
| Base | (46.8, 15.4) | (66.3, 83.3) | (47.9, 17.1) | (54.4, 61.7) |
| +T1+T_{1} | (68.4, 47.4) | (66.3, 83.3) | (54.8, 32.7) | (54.4, 61.7) |
| +T2+T_{2} | (89.5, 81.2) | (90.8, 96.0) | (95.0, 85.3) | (81.7, 85.2) |
| +T3+T_{3} | (91.1, 81.4) | (91.5, 96.2) | (95.5, 87.0) | (82.1, 85.4) |

\\captionof

tableContext optimization ablation.

| Local. | Global. | MVTec AD | VisA |
| Pixel-level | Image-level | Pixel-level | Image-level |
| ✗ | ✗ | (71.7, 57.7) | (68.8, 85.8) | (74.7, 62.1) | (61.1, 69.1) |
| ✗ | ✓ | (80.3, 77.8) | (89.9, 95.4) | (86.6, 78.1) | (82.2, 84.9) |
| ✓ | ✗ | (91.0, 80.4) | (89.9, 96.0) | (95.2, 86.5) | (79.5, 83.2) |
| ✓ | ✓ | (91.1, 81.4) | (91.5, 96.2) | (95.5, 87.0) | (82.1, 85.4) |

![](https://arxiv.org/html/2310.18961v12/x15.png)

Figure 6: DPAM component ablation.

##### Context optimization

Next we examine key modules in detail. The object-agnostic prompt learning is the most effective module, and it is driven by our glocal context optimization, so we consider two different optimization terms, local and global losses, in Eq. [2](https://arxiv.org/html/2310.18961v12#S3.E2 "In Glocal context optimization ‣ 3.3 Learning generic abnormality and normality prompts ‣ 3 AnomalyCLIP: object-agnostic prompt learning ‣ AnomalyCLIP: Object-agnostic Prompt Learning for Zero-shot Anomaly Detection"). The results are shown in Table [4.3](https://arxiv.org/html/2310.18961v12#S4.SS3.SSS0.Px1 "Module ablation ‣ 4.3 Ablation study ‣ 4 Experiments ‣ AnomalyCLIP: Object-agnostic Prompt Learning for Zero-shot Anomaly Detection"). Both global and local context optimization contribute to the superiority of AnomalyCLIP. Global context optimization helps to capture global anomaly semantics, thus enabling more accurate image-level detection. Compared to global context optimization, local context optimization incorporates local anomaly semantics, which improves pixel-level performance and complements image-level performance. By synthesizing these two optimization strategies, AnomalyCLIP generally achieves better performance than using them individually.

##### DPAM strategy ablation

AnomalyCLIP uses VV-VV self-attention by default. Here we study the effectiveness of using two other DPAM strategies, including QQ-QQ and KK-KK self-attention, resulting in two AnomalyCLIP variants, namely AnomalyCLIPqq and AnomalyCLIPkk. The comparison results are presented in Fig. [6](https://arxiv.org/html/2310.18961v12#S4.F6 "Figure 6 ‣ Module ablation ‣ 4.3 Ablation study ‣ 4 Experiments ‣ AnomalyCLIP: Object-agnostic Prompt Learning for Zero-shot Anomaly Detection"). AnomalyCLIPqq achieves similar segmentation capabilities as AnomalyCLIP but suffers from degradation in detecting image-level anomalies. Conversely, while AnomalyCLIPkk performs well in anomaly classification, its segmentation performance is less effective than AnomalyCLIP and AnomalyCLIPqq. The VV-VV self-attention is generally recommended in AnomalyCLIP. Detailed analysis of DPAM can be seen in Appendix [C](https://arxiv.org/html/2310.18961v12#A3 "Appendix C Detailed Analysis of DPAM ‣ AnomalyCLIP: Object-agnostic Prompt Learning for Zero-shot Anomaly Detection").

5 Related Work
--------------

##### Zero-shot anomaly detection

ZSAD relies on the model’s strong transferability to handle unseen anomalies (aota2023zero). CLIP-AD (liznerski2022exposing) and ZOC (esmaeilpour2022zero) are early studies in utilizing CLIP for ZSAD, but they mainly focus on the anomaly classification task. ACR (li2023zero) requires tuning on target-domain-relevant auxiliary data for ZSAD on different target datasets, while AnomalyCLIP can be applied to different datasets after it is trained on one general dataset. A very recent approach WinCLIP (jeong2023winclip) presents a seminal work that leverages CLIP for zero-shot classification and segmentation. It uses a large number of hand-crafted text prompts and involves multiple forward passes of image patches for anomaly segmentation. To tackle this inefficiency, VAND (chen2023zero) introduces learnable linear projection techniques to enhance the modeling of local visual semantics. However, these approaches suffer from insufficiently generalized textual prompt embeddings, which degrades their performance in identifying anomalies associated with various unseen object semantics. AnomalyCLIP utilizes only two object-agnostic learnable text prompts to optimize the generic text prompts of abnormality and normality, and it can obtain segmentation results with just a single forward pass. AnomalyGPT (gu2023anomalygpt) is a concurrent work in utilizing foundation models for AD, but it is designed for unsupervised/few-shot AD with manually crafted prompts.

##### Prompt learning

Rather than resorting to full network fine-tuning, prompt learning emerges as a parameter-efficient alternative to achieve satisfactory results (sun2022dualcoop; khattak2023maple; kim2023zegot; zhou2022conditional). CoOp (zhou2022learning) introduces learnable text prompts for few-shot classification. On this basis, DenseCLIP (rao2022denseclip) extends prompt learning to dense prediction tasks with an extra image decoder. Instead, AnomalyCLIP proposes object-agnostic prompt learning for anomaly detection, blocking out the potential adverse impact of the diverse object semantics on anomaly detection. Benefiting from the glocal context optimization, AnomalyCLIP can capture local anomaly semantics such that we can simultaneously perform classification and segmentation tasks without an additional decoder network like rao2022denseclip.

6 Conclusion
------------

In this paper, we tackle a challenging yet significant area of anomaly detection, ZSAD, in which there is no available data in the target dataset for training. We propose AnomalyCLIP to improve the weak generalization performance of CLIP for ZSAD. We introduce object-agnostic prompt learning to learn generic abnormality/normality text prompts for generalized ZSAD on image datasets of diverse foreground objects. Further, to incorporate global and local anomaly semantics into AnomalyCLIP, we devise a joint global and local context optimization to optimize the object-agnostic text prompts. Extensive experimental results on 17 public datasets demonstrate that AnomalyCLIP achieves superior ZSAD performance.
