"""类目改版标注转换与模型比较工具。

模块划分:
  synthetic  仿真数据生成 (类目树/改版规则/图片特征/标注/人工重标)
  taxonomy   新旧类目与改版规则解析, 关系梳理与矛盾检测
  classifier numpy softmax 多分类器
  convert    历史标注转换, 一拆多半自动归类, 人工复核队列
  train      新模型多方案训练
  evaluate   同口径模型评测 (含丢弃拆分大类的对照)
  report     静态可视化页面
  pipeline   一键流水线
"""

__version__ = "1.0.0"
