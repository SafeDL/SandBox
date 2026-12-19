### 场景生成是否为SOTIF做好了准备？一项系统性文献综述 (Is Scenario Generation Ready for SOTIF? A Systematic Literature Review)

#### 介绍 (Introduction)

近年来，高级驾驶辅助系统（ADAS）的自动化程度不断提高，旨在提升道路交通的安全性和舒适性。高度自动化的ADAS与自动驾驶系统（ADS）之间的差距似乎正在消失。现有的标准如ISO 26262已不足以满足验证和确认（V&V）的需求。因此，“预期功能安全”（SOTIF）标准（ISO 21448）和联合国欧洲经济委员会法规R157要求进行基于场景的测试（SBT）。

SBT在一个驾驶场景中研究被测系统（SUT）的行为。然而，SOTIF标准虽然在2022年7月正式发布，但缺少一个关键细节阻碍了其实际应用：如何实际地为基于场景的测试生成场景？SOTIF既没有指定生成场景的技术，也没有提供评估生成的逻辑或具体场景是否满足其要求的指标。这导致测试人员、制造商和立法者在如何设计好的测试场景、何时发布ADS以及批准何种场景套件上存在不确定性。

当前的研究活动虽然提出了多种场景生成方法，但并未评估所生成的场景是否符合SOTIF的要求。本文通过进行系统性文献综述（SLR），旨在识别能够生成符合SOTIF标准要求的场景的技术，从而使基于场景的测试得以实际应用。

#### 摘要 (Abstract)

Scenario-based testing is considered state-of-the￾art to verify and validate Advanced Driver Assistance Systems or Automated Driving Systems. Due to the official launch of the SOTIF-standard (ISO 21448), scenario-based testing becomes more and more relevant for releasing those Highly Automated Driving Systems. However, an essential missing detail prevent the practical application of the SOTIF-standard: How to practically generate scenarios for scenario-based testing? In this paper, we perform a Systematic Literature Review to identify techniques that generate scenarios complying with requirements of the SOTIF-standard. We classify existing scenario generation techniques and evaluate the characteristics of generated sce￾narios wrt. SOTIF requirements. We investigate which details of the real-world are covered by generated scenarios, whether scenarios are specific for a system under test or generic, and whether scenarios are designed to minimize the set of unknown and hazardous scenarios. We conclude that scenarios generated with existing techniques do not comply with requirements implied by the SOTIF-standard; hence, we propose directions for future research.

#### 核心目标与背景 (Core Goal and Background)

##### 动机 (Motivation)

SOTIF标准（ISO 21448）的发布，使得基于场景的测试成为验证和确认（V&V）高级驾驶辅助系统（ADAS）和自动驾驶系统（ADS）的关键环节。该标准旨在减少因驾驶功能与环境交互而导致的意外行为。SOTIF的核心目标是最小化未知且危险的场景集。为此，标准提出了两个基本要求：
1.  **Req-1**: 生成的场景必须覆盖整个操作设计域（ODD）和可预见的误用场景。
2.  **Req-2**: 生成的场景应有助于最小化（未知）危险场景集。

然而，SOTIF标准并未提供具体的方法或指标来指导如何生成和评估这些场景。这为制造商发布具有可接受残余风险的ADS带来了实际困难。本文的动机正是为了解决这一实践应用中的关键缺失环节，即系统性地梳理和评估现有的场景生成技术是否能满足SOTIF的要求。

##### 相关工作 (Related Work)

现有的文献通常将场景生成技术二元地划分为“数据驱动”和“知识驱动”。这种分类无法完全覆盖所有方法，例如基于优化的技术或组合生成技术。一些研究提出了更细粒度的分类，如区分“随机”、“数据驱动”、“优化”和“组合”生成，但未进行验证。

虽然已有多篇关于SBT的综述性文章，但它们大多未将重点放在对所有现有具体场景生成技术的全面分类上，更重要的是，据作者所知，目前还没有任何综述或SLR从SOTIF合规性的角度来探讨场景生成方法的适用性。因此，本研究的新颖之处在于，它不仅旨在基于现有文献定量地验证一个更细粒度的场景生成技术分类，而且还首次探讨了这些技术是否适合生成满足SOTIF隐含要求的场景。

#### 贡献 (Contribution)

本文通过系统性文献综述（SLR）做出以下贡献：
*   根据场景生成技术对现有方法进行结构化分类。
*   分析现有场景生成技术所生成的场景是否符合SOTIF的要求。
*   为符合SOTIF要求的未来场景生成研究提出方向。

#### 总体框架/研究方法 (Overall Framework / Research Methodology)

本文遵循Kitchenham提出的指南进行系统性文献综述（SLR），其流程如下图1所示。

<div style="text-align: center;">
    <img src="placeholder_for_figure_1" alt="Figure 1" style="width:80%;">
    <p><b>图1: 根据Kitchenham [36]进行的系统性文献综述（SLR）指南</b></p>
</div>

整个过程分为三个主要阶段：
1.  **规划文献综述**:
    *   **研究问题 (IV.A)**: 从研究目标出发，设定了核心研究问题。
        *   **RQ1**: 用于SBT的场景生成技术有哪些？
        *   **RQ2**: 现有方法生成的场景是否符合SOTIF的要求？该问题又细分为三个子问题：
            *   **RQ2.1**: 生成的场景覆盖了真实世界的哪些细节？
            *   **RQ2.2**: 生成的场景是否是SUT特定的？
            *   **RQ2.3**: 场景是否被设计用来触发危险行为？
    *   **搜索过程 (IV.B)**: 定义了包含“scenario*”、“generat*”、“autonomous driving”等关键词的搜索字符串，并在ACM Digital Library、IEEE Xplore和Google Scholar等常用学术搜索引擎中进行搜索。
    *   **纳入/排除标准 (IV.C)**: 设定了正式和内容相关的标准。正式标准要求文章是经过同行评审的、英文的、公开可获取的。内容标准要求文章聚焦于汽车领域的场景生成，且场景定义与SOTIF或相关标准一致。

2.  **研究结果**: 对搜索到的文献进行筛选和分析。

3.  **讨论**: 基于分析结果回答研究问题。

#### 详细分析/研究结果 (Detailed Analysis / Study Results)

**文献筛选结果**

研究团队共收集了892篇文章，去重后剩余779篇。经过正式标准和内容相关标准的筛选，最终有159篇相关文章被纳入分析。所有相关文章及其分类都已在线发布。

**文献元数据分析**

<div style="text-align: center;">
    <img src="placeholder_for_figure_2" alt="Figure 2" style="width:80%;">
    <p><b>图2: 每年发表的相关文章数量</b></p>
</div>

<div style="text-align: center;">
    <img src="placeholder_for_figure_3" alt="Figure 3" style="width:80%;">
    <p><b>图3: 各个会议/期刊发表的相关文章数量。为便于阅读，仅展示贡献两篇或以上相关文章的会议/期刊。</b></p>
</div>

如图2所示，从2017年到2022年，相关文章数量呈上升趋势，表明该领域的研究兴趣持续增长。图3显示，发表相关文章的主要会议集中在智能交通系统（ITSC）和智能车辆（IV）等领域。

**研究问题回答**

**RQ1: 用于SBT的场景生成技术有哪些？**

通过对159篇文献的分析，本文将场景生成技术归纳为五个主要类别：
1.  **数据驱动 (Data-driven)**: 从真实世界观测数据库中派生场景，例如通过重建、聚类、机器学习或统计分析。
2.  **基于优化 (Optimization-based)**: 定义一个适应度函数，并通过最大化或最小化该函数来生成场景。
3.  **组合式 (Combinational)**: 通过系统地选择和组合原子化的场景元素来生成场景。
4.  **基于专家 (Expert-based)**: 利用专家知识（如交通规则、人类行为模型）来参数化场景。
5.  **随机式 (Random)**: 随机选择参数或道路元素来生成场景。

<div style="text-align: center;">
    <img src="placeholder_for_figure_4" alt="Figure 4" style="width:80%;">
    <p><b>图4: 现有文献中场景生成技术（内圈）及其细分（外圈）的分布情况。</b></p>
</div>

如图4所示，数据驱动和基于优化的方法是主流，占了绝大多数，而随机生成方法的比例非常小，说明场景生成主要是系统性的。

**RQ2: 现有场景生成技术是否满足SOTIF要求？**

**RQ2.1: 生成的场景覆盖了真实世界的哪些细节？**

为了评估覆盖完备性，本文使用了Bagschik等人提出的五层场景结构（E1-E5）。
*   E1: 道路的轨迹和表面
*   E2: 道路设施（车道线、交通信号灯等）
*   E3: 道路的临时调整（施工区等）
*   E4: 动态元素（车辆、行人等）
*   E5: 天气条件

<div style="text-align: center;">
    <img src="placeholder_for_figure_5" alt="Figure 5" style="width:80%;">
    <p><b>图5: (a) 所有场景生成方法和 (b) 按场景生成技术分类所覆盖的场景层级（E1-E5）。</b></p>
</div>

分析发现（图5），当前研究的重点在E4（动态元素），特别是数据驱动和基于优化的技术。组合式和基于专家的技术则对所有层级的覆盖较为均衡。E3（临时调整）得到的关注最少。

<div style="text-align: center;">
    <img src="placeholder_for_figure_6" alt="Figure 6" style="width:95%;">
    <p><b>图6: S1 - S151篇文章所覆盖的场景层级；按场景生成技术划分。颜色强度表示文章的关注点。垂直线上蓝色方块越多，场景覆盖越完整。灰色方块越多，文章越专注于特定的场景元素。贡献度分为：无、有潜力、概念上、有评估。</b></p>
</div>

在单个方法的完备性方面（图6），没有一个自动化方法（数据驱动、优化、组合式）能够覆盖所有可能与真实世界ODD相关的元素（如碎石路、黄色车道线、故障交通灯、摩托车、雪天等）。因此，就SOTIF的Req-1而言，现有的自动化场景生成方法在模拟真实世界方面是不完备的，但覆盖一个有限的ODD是可能的。

**RQ2.2: 生成的场景是否是SUT特定的？**

<div style="text-align: center;">
    <img src="placeholder_for_figure_7" alt="Figure 7" style="width:80%;">
    <p><b>图7: 按场景生成技术划分，需要SUT系统信息的文章比例。绿色代表需要，蓝色代表不需要。</b></p>
</div>

如图7所示，基于优化的方法显著地需要SUT的系统信息来生成场景，而数据驱动、组合式和基于专家的方法则多数不需要。SUT特定的场景生成侧重于“利用”（exploitation），旨在找到最关键或最危险的场景；而通用场景生成侧重于“探索”（exploration），旨在发现新的、未知的场景空间区域。为了最小化未知危险场景，需要在探索和利用之间取得谨慎的平衡。

**RQ2.3: 场景是否被设计用来触发危险行为？**

本文根据SOTIF的四象限分类（已知/未知 vs. 危险/不危险）对生成的场景进行分析。
*   **已知场景**: 基于真实世界观察、现有数据库或专家知识设计的场景。
*   **未知场景**: 其他场景。
*   **危险场景**: 明确包含潜在触发条件（如濒临碰撞事故）的场景。

<div style="text-align: center;">
    <img src="placeholder_for_figure_8" alt="Figure 8" style="width:90%;">
    <p><b>图8: 根据SOTIF标准的场景分类。(a) 所有方法 和 (b) 按场景生成技术聚类。点的大小和位置表示对特定场景类别有贡献的方法数量。</b></p>
</div>

如图8所示，现有方法覆盖了所有四个SOTIF类别。
*   **基于优化的技术**主要生成危险场景（已知和未知）。
*   **组合式技术**探索整个场景空间，可以生成所有类型的场景。
*   **数据驱动技术**主要生成已知的、现实的场景（危险和不危险）。
*   **基于专家的技术**侧重于已知的危险场景。

数据驱动技术生成现实场景，而优化和组合技术生成的人工场景是否能恰当代表真实世界，仍需验证。

#### 文献分析与评估 (Literature Analysis and Evaluation)

本文作为一项系统性文献综述，其“测试”环节体现在对所选文献的系统性分析和评估上。作者通过对159篇论文进行量化分析，得出了关于不同技术类别的使用频率、场景细节覆盖度、SUT依赖性以及SOTIF场景类别分布的结论。这些量化指标（如图4至图8中的百分比和数量统计）为研究结论提供了坚实的数据支持。

**有效性威胁 (Threats to Validity)**

作者也讨论了研究的有效性威胁：
*   **内部有效性**: 存在对文章误解导致分类错误的风险。为缓解此风险，研究结论不基于单一或少数文章，且分类由两名研究人员独立完成并交叉检查。搜索源和搜索词的选择也可能引入偏差，但作者通过专家知识和迭代优化来减轻此威胁。
*   **外部有效性**: SOTIF要求作为评估范围可能不具备普适性。但作者认为，SOTIF作为官方标准在汽车领域被广泛接受，因此该范围是合理且重要的。

#### 结论与未来工作 (Conclusion and Future Work)

**结论**

本文通过系统性文献综述，分析了现有的场景生成技术，并评估了它们是否满足SOTIF标准的要求。研究发现，现有的场景生成技术可分为五类：数据驱动、基于优化、组合式、基于专家和随机式。

研究表明，当前没有任何一种单一的场景生成技术能够完全满足SOTIF的要求。数据驱动技术擅长生成**现实**的场景，基于优化的技术擅长发现能触发SUT**危险**行为的场景，而组合式技术有潜力生成具有**代表性**的场景子集。然而，它们各自存在局限性：数据驱动方法依赖输入数据集，优化方法可能陷入局部最优而缺乏探索，组合方法不明确选择危险场景。

总而言之，使用现有单一技术生成的场景不符合SOTIF标准所隐含的要求。

**未来工作**

为了弥补这一差距，本文提出了以下未来研究方向：
1.  **结合现有场景生成技术**: 为了生成既具代表性（组合式）、又能触发危险条件（基于优化）、又贴近现实（数据驱动）的场景，需要将这些技术结合起来。
2.  **保证可扩展性**: 场景生成过程需要具备高可扩展性，以生成能够代表大规模ODD或真实世界的场景套件。
3.  **开发评估指标**: 需要定义独立于场景生成过程的指标，用于评估场景套件的质量，例如可以应用突变测试来评估场景套件检测SUT中错误的能力。

#### 综合分析 (Comprehensive Analysis)

*   **文章提出的问题**:
    本文精准地指出了自动驾驶安全验证领域的一个核心痛点：尽管SOTIF标准强制要求进行基于场景的测试，但它并未提供如何生成和评估测试场景的具体方法，导致标准在实践中难以落地。这是一个非常实际且重要的问题。

*   **解决问题的思路与质量**:
    作者采用了系统性文献综述（SLR）这一严谨的学术方法来应对该问题。思路清晰，步骤明确：首先，通过广泛的文献搜索和筛选，建立一个全面的研究基础；其次，提出一个比现有二元分类更精细、更全面的场景生成技术分类法；最后，从SOTIF的两个核心要求（ODD覆盖完备性、最小化危险场景）出发，创建了一套评估框架（RQ2.1, 2.2, 2.3），并系统地分析了各类技术的优劣势。整个论证过程基于对159篇论文的量化数据，使得结论具有很强的说服力。研究质量很高，为该领域的研究者提供了一个清晰的现状图景和明确的未来方向。

*   **与类似工作的比较**:
    本文在开头就明确指出了与现有综述工作的不同之处。以往的综述要么分类体系过于简单（如“数据驱动”vs“知识驱动”），无法涵盖所有方法，要么没有从SOTIF合规性这一关键应用角度进行评估。本文的贡献在于其**系统性**、**分类的全面性**和**评估视角的独特性**。它不仅验证了一个更细粒度的五类技术划分，更是首次将这些技术直接与SOTIF标准的要求进行对标分析，填补了理论研究与标准实践之间的鸿沟。因此，相比于其他相关综述，本文的结论更具实践指导意义。