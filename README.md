task1  :
        dataset.py               加载数据，生成索引
        model.py                 模型架构，模型提取Image embedding 和text embedding
        task1.py                 主程序
运行时，设置数据路径、模型路径为本地路径，设置结果保存路径和相关超参数，执行task1.py会得到不同模型的Recall@K结果
task2 : 
        dataset.py               加载数据，生成索引
        caption_model.py         模型架构，模型提取Image embedding 和text embedding
        caption_eval.py          借助pycocoevalcap库完成指标评测，给出Bleu/Cider
        task2.py                 主程序
运行时，设置数据路径、模型路径为本地路径，设置结果保存路径和相关超参数，执行task2.py会得到blip和blip2的指标
task3 ：
(这部分与任务一对应，对模型提取的Image embedding 和text embedding做二维可视化，前两部分代码与任务一基本一致）
      dataset.py                加载数据，生成索引
      model.py                  模型架构，模型提取Image embedding 和text embedding
      task3_A.py                对模型提取的Image embedding 和text embedding做PCA  
      task3_B.py                给定Image找最近的5个caption，给定text找最近的5个Image
运行时，数据路径和模型路径同任务一，执行task3_A.py得到PCA结果以及Image embedding 和text embedding数据，再执行task3_B.py对embedding数据进一步得到具体案例以分析
