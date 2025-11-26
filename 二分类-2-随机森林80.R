# 模型机器---R语言tidymodels包机器学习分类与回归模型---二分类---随机森林

# https://www.tidymodels.org/find/parsnip/
# https://parsnip.tidymodels.org/reference/rand_forest.html
# https://parsnip.tidymodels.org/reference/details_rand_forest_randomForest.html

# 模型评估指标
# https://cran.r-project.org/web/packages/yardstick/vignettes/metric-types.html
setwd("C:/Users/32894/Desktop/正式实验_80+")
library(tidymodels)
read.csv("test_final_final.csv")->testdata
read.csv("train_final_final.csv")->traindata

# 读取数据
# 修正变量类型
# 将分类变量转换为factor
for(i in c(1,11:21)){
  traindata[[i]] <- factor(traindata[[i]])
}

# 变量类型修正后数据概况
skimr::skim(traindata)

# 将分类变量转换为factor
for(i in c(1,11:21)){
  testdata[[i]] <- factor(testdata[[i]])
}
# 变量类型修正后数据概况
skimr::skim(testdata)


# 首先处理 traindata
# 获取所有列的索引
all_cols <- 1:ncol(traindata)
# 排除已经转换为因子的列（第1,17-21列）
cols_to_convert <- all_cols[-c(1, 11:21)]

# 将这些列转换为数值类型
traindata[cols_to_convert] <- lapply(traindata[cols_to_convert], function(x) {
  as.numeric(as.character(x))
})

# 同样处理 testdata
all_cols_test <- 1:ncol(testdata)
cols_to_convert_test <- all_cols_test[-c(1, 11:21)]

testdata[cols_to_convert_test] <- lapply(testdata[cols_to_convert_test], function(x) {
  as.numeric(as.character(x))
})

# 检查转换后的数据概况
skimr::skim(traindata)
skimr::skim(testdata)
##############################################################
##############################################################

# 数据预处理
# 先对照训练集写配方
datarecipe <- recipe(y ~ ., traindata) %>%
  step_naomit(all_predictors(), skip = F) %>%
  step_dummy(all_nominal_predictors()) %>% # 若无需shap图形则可无此步骤
  prep()
datarecipe

# 按方处理训练集和测试集
traindata2 <- bake(datarecipe, new_data = NULL) %>%
  dplyr::select(y, everything())
testdata2 <- bake(datarecipe, new_data = testdata) %>%
  dplyr::select(y, everything())

# 数据预处理后数据概况
skimr::skim(traindata2)
skimr::skim(testdata2)


##############################################################

# 训练模型
# 设定模型
model_rf <- rand_forest(
  mode = "classification",
  engine = "randomForest",
  mtry = tune(),
  trees = tune(),
  min_n = tune()
) %>%
  set_args(importance = T)
model_rf

# workflow
wk_rf <- 
  workflow() %>%
  add_model(model_rf) %>%
  add_formula(y ~ .)
wk_rf

# 重抽样设定-5折交叉验证
set.seed(42)
folds <- vfold_cv(traindata2, v = 10)
folds

# 超参数寻优范围
hpset_rf <- parameters(
  mtry(range = c(2, 10)), 
  trees(range = c(800, 1000)),
  min_n(range = c(20, 50))
)
hpgrid_rf <- grid_regular(hpset_rf, levels = c(2, 2, 2))
hpgrid_rf


# 交叉验证网格搜索过程
set.seed(42)
tune_rf <- wk_rf %>%
  tune_grid(resamples = folds,
            grid = hpgrid_rf,
            metrics = metric_set(yardstick::accuracy, 
                                 yardstick::roc_auc, 
                                 yardstick::pr_auc),
            control = control_grid(save_pred = T, verbose = T))

# 图示交叉验证结果
autoplot(tune_rf)
eval_tune_rf <- tune_rf %>%
  collect_metrics()

eval_tune_rf


# 经过交叉验证得到的最优超参数
hpbest_rf <- tune_rf %>%
  select_best(metric = "roc_auc")
hpbest_rf


# 采用最优超参数组合训练最终模型
set.seed(42)
final_rf <- wk_rf %>%
  finalize_workflow(hpbest_rf) %>%
  fit(traindata2)
final_rf

# 提取最终的算法模型
final_rf2 <- final_rf %>%
  extract_fit_engine()
saveRDS(final_rf2, file = "final_rf.rds")

# 随机森林树的数量与误差演变
plot(final_rf2, main = "随机森林树的数量与误差演变")
legend("top", 
       legend = colnames(final_rf2$err.rate),
       lty = 1:3,
       col = 1:3,
       horiz = T)

# 变量重要性
importance(final_rf2)
varImpPlot(final_rf2, main = "变量重要性")

# 偏依赖图
partialPlot(final_rf2, 
            pred.data = as.data.frame(traindata2), 
            x.var = ckmb,
            which.class = "T")

##############################################################

# 应用模型-预测训练集
predtrain_rf <- final_rf %>%
  predict(new_data = traindata2, type = "prob") %>%
  bind_cols(traindata2 %>% select(y)) %>%
  mutate(dataset = "train")
predtrain_rf

# 评估模型ROC曲线-训练集上
contrasts(traindata2$y)
roctrain_rf <- predtrain_rf %>%
  roc_curve(y, .pred_1, event_level = "second") %>%
  mutate(dataset = "train")
autoplot(roctrain_rf)

# 约登法则对应的p值
yueden_rf <- roctrain_rf %>%
  mutate(yueden = sensitivity + specificity - 1) %>%
  slice_max(yueden) %>%
  pull(.threshold)
yueden_rf
# 预测概率+约登法则=预测分类
predtrain_rf2 <- predtrain_rf %>%
  mutate(.pred_class = 
           factor(ifelse(.pred_1 >= yueden_rf, "1", "0")))
predtrain_rf2
# 混淆矩阵
cmtrain_rf <- predtrain_rf2 %>%
  conf_mat(truth = y, estimate = .pred_class)
cmtrain_rf
autoplot(cmtrain_rf, type = "heatmap") +
  scale_fill_gradient(low = "white", high = "skyblue") +
  theme(text = element_text(size = 15))
# 合并指标
eval_train_rf <- cmtrain_rf %>%
  summary(event_level = "second") %>%
  bind_rows(predtrain_rf %>%
              roc_auc(y, .pred_1, event_level = "second")) %>%
  mutate(dataset = "train")
eval_train_rf

##############################################################

# 应用模型-预测测试集
predtest_rf <- final_rf %>%
  predict(new_data = testdata2, type = "prob") %>%
  bind_cols(testdata2 %>% select(y)) %>%
  mutate(dataset = "test") %>%
  mutate(model = "rf")
predtest_rf

# 评估模型ROC曲线-测试集上
roctest_rf <- predtest_rf %>%
  roc_curve(y, .pred_1, event_level = "second") %>%
  mutate(dataset = "test")
autoplot(roctest_rf)


# 预测概率+约登法则=预测分类
predtest_rf2 <- predtest_rf %>%
  mutate(.pred_class = 
           factor(ifelse(.pred_1 >= yueden_rf, "1", "0")))
predtest_rf2
# 混淆矩阵
cmtest_rf <- predtest_rf2 %>%
  conf_mat(truth = y, estimate = .pred_class)
cmtest_rf
autoplot(cmtest_rf, type = "heatmap") +
  scale_fill_gradient(low = "white", high = "skyblue") +
  theme(text = element_text(size = 15))
# 合并指标
eval_test_rf <- cmtest_rf %>%
  summary(event_level = "second") %>%
  bind_rows(predtest_rf %>%
              roc_auc(y, .pred_1, event_level = "second")) %>%
  mutate(dataset = "test")
eval_test_rf


##############################################################

# 合并训练集和测试集上ROC曲线
roctrain_rf %>%
  bind_rows(roctest_rf) %>%
  mutate(dataset = factor(dataset, levels = c("train", "test"))) %>%
  ggplot(aes(x = 1-specificity, y = sensitivity, color = dataset)) +
  geom_path(linewidth = 1) +
  theme_bw()
  

# 合并训练集和测试集上性能指标
eval_rf <- eval_train_rf %>%
  bind_rows(eval_test_rf) %>%
  mutate(model = "rf")
eval_rf

#############################################################

# 最优超参数的交叉验证指标平均结果
eval_best_cv_rf <- eval_tune_rf %>%
  inner_join(hpbest_rf[, 1:3])
eval_best_cv_rf

# 最优超参数的交叉验证指标具体结果
eval_best_cv5_rf <- tune_rf %>%
  collect_predictions() %>%
  inner_join(hpbest_rf[, 1:3]) %>%
  group_by(id) %>%
  roc_auc(y, .pred_1) %>%
  ungroup() %>%
  mutate(model = "rf") %>%
  inner_join(eval_best_cv_rf[c(4,6,8)])
eval_best_cv5_rf

# 保存评估结果
save(final_rf,
     predtest_rf,
     eval_rf,
     eval_best_cv5_rf, 
     file = "E:/桌面/学习/mimic数据库学习/机器学习/正式试验_65-/图表/model/evalresult_rf.RData")

# 最优超参数的交叉验证指标图示
eval_best_cv5_rf %>%
  filter(.metric == "roc_auc") %>%
  ggplot(aes(x = id, y = .estimate, group = 1)) +
  geom_point() +
  geom_line() +
  scale_y_continuous(limits = c(0, 1)) +
  labs(x = "", y = "roc_auc") +
  theme_bw()

# 最优超参数的交叉验证图示
tune_rf %>%
  collect_predictions() %>%
  inner_join(hpbest_rf[, 1:3]) %>%
  group_by(id) %>%
  roc_curve(y, .pred_1, event_level = "second") %>%
  ungroup() %>%
  ggplot(aes(x = 1-specificity, y = sensitivity, color = id)) +
  geom_path(linewidth = 1) +
  theme_bw()


###################################################################

# 自变量数据集
colnames(traindata2)
traindatax <- traindata2[,-1]
colnames(traindatax)

# iml包
library(iml)
predictor_model <- Predictor$new(
  final_rf, 
  data = traindatax,
  y = traindata2$y,
  predict.function = function(model, newdata){
    predict(model, newdata, type = "prob") %>%
      pull(2)
  }
)

# 变量重要性-基于置换
imp_model <- FeatureImp$new(
  predictor_model, 
  loss = function(actual, predicted){
    return(1-Metrics::auc(as.numeric(actual=="Yes"), predicted))
  }
)
# 数值
imp_model$results
# 图示
imp_model$plot() +
  theme_bw()


# 变量效应
pdp_model <- FeatureEffect$new(
  predictor_model, 
  feature = "Age",
  method = "pdp"
)
# 数值
pdp_model$results
# 图示
pdp_model$plot() +
  theme_bw()

# 所有变量的效应全部输出
effs_model <- FeatureEffects$new(predictor_model, method = "pdp")
# 数值
effs_model$results
# 图示
effs_model$plot()

# 单样本shap分析
shap_model <- Shapley$new(
  predictor_model, 
  x.interest = traindatax[1,]
)
# 数值
shap_model$results
# 图示
shap_model$plot() +
  theme_bw()

# 基于所有样本的shap分析
# fastshap包
library(fastshap)
shap <- explain(
  final_rf, 
  X = as.data.frame(traindata2),
  nsim = 10,
  adjust = T,
  pred_wrapper = function(model, newdata) {
    predict(model, newdata, type = "prob") %>% pull(2)
  }
)

# 单样本图示
force_plot(object = shap[1L, ], 
           feature_values = as.data.frame(traindatax)[1L, ], 
           baseline = mean(predtrain_rf$.pred_Yes), 
           display = "viewer") 

# 变量重要性
autoplot(shap, fill = "skyblue") +
  theme_bw()

feature_name_mapping <- c(
  "Sedatives_X1" = "Sedatives","Opioids_X1"="Opioids","Vasoactive_Drugs_X1"="Vasoactive Drugs",
  "Oxygenation_Index"="Oxygenation Index","D_Dimer"="D-Dimer","CHD_X1"="CHD","Sepsis_X1"="Sepsis",
  "Lipid_Lowering_X1"="Lipid Lowering Drugs","Pneumonia_X1"="Pneumonia","Gender_X1"="Male","Stroke_X1"="Stroke",
  "Gender_X0"="Female","COPD_X1"="COPD","Anticoagulants_X1"="Anticoagulants")
variable_to_hide <- c("HTN_total_X2") 
# 步骤2：在数据处理流程中应用名称映射
data1 <- shap %>%
  as.data.frame() %>%
  dplyr::mutate(id = 1:n()) %>%
  pivot_longer(cols = -(ncol(traindatax)+1), values_to = "shap") %>%
  # 应用名称映射
  dplyr::mutate(name = dplyr::recode(name, !!!feature_name_mapping))

shapimp <- data1 %>%
  dplyr::group_by(name) %>%
  dplyr::summarise(shap.abs.mean = mean(abs(shap))) %>%
  dplyr::arrange(shap.abs.mean) %>%
  dplyr::mutate(name = forcats::as_factor(name))

data2 <- traindatax  %>%
  dplyr::mutate(id = 1:n()) %>%
  pivot_longer(cols = -(ncol(traindatax)+1)) %>%
  # 应用相同的名称映射
  dplyr::mutate(name = dplyr::recode(name, !!!feature_name_mapping))

# 步骤3：在绘图代码中使用新名称
library(ggbeeswarm)
data1 %>%
  left_join(data2) %>%
  dplyr::rename("feature" = "name") %>%
  dplyr::filter(feature != variable_to_hide) %>%
  dplyr::group_by(feature) %>%
  dplyr::mutate(
    value = (value - min(value)) / (max(value) - min(value)),
    feature = factor(feature, levels = levels(shapimp$name)[levels(shapimp$name) != variable_to_hide])
  ) %>%
  dplyr::ungroup() %>%
  ggplot(aes(x = shap, y = feature, color = value)) +
  geom_quasirandom(width = 0.2) +
  scale_color_gradient(
    low = "blue", 
    high = "red", 
    breaks = c(0, 1), 
    labels = c(" Low", "High "), 
    guide = guide_colorbar(
      barwidth = 1, 
      barheight = 20,
      ticks = FALSE,
      title.position = "right",
      title.hjust = 0.5
    )
  ) +
  labs(
    x = "SHAP value", 
    y = "Feature",
    color = "Feature value"
  ) +
  theme_bw() +
  theme(
    # 增大并加粗y轴标签（特征名称）
    axis.text.y = element_text(size = 15, face = "bold"),
    
    # 增大并加粗坐标轴标题
    axis.title.x = element_text(size = 16, face = "bold"),     # SHAP value标题
    axis.title.y = element_text(size = 16, face = "bold"),     # Feature标题
    
    # 增大并加粗图例标题
    legend.title = element_text(size = 16, face = "bold", angle = -90, vjust = 0.5),
    
    # (可选) 如果需要也增大图例标签
    legend.text = element_text(size = 12),
    
    # (可选) 增大y轴刻度间距（使特征标签不拥挤）
    axis.ticks.length.y = unit(0.3, "cm")
  )

# 单变量shap图示
data1 %>%
  left_join(data2) %>%
  dplyr::rename("feature" = "name") %>%
  dplyr::filter(feature == "MaxHR") %>%
  ggplot(aes(x = value, y = shap)) +
  geom_point() +
  geom_smooth(se = F, span = 0.5) +
  labs(x = "MaxHR") +
  theme_bw()

#####################外部验证
# 将分类变量转换为factor
setwd("E:/桌面/学习/mimic数据库学习/机器学习/正式试验_65-")
read.csv("outtest插补后.csv")->imput

for(i in c(1,18:23)){
  imput[[i]] <- factor(imput[[i]])
}
outtestdata2 <- bake(datarecipe, new_data = imput) %>%
  dplyr::select(y, everything())

# 1. 检查缺失的列名
missing_cols <- setdiff(names(traindata2), names(outtestdata2))

if (length(missing_cols) > 0) {
  message("验证集中缺失的列: ", paste(missing_cols, collapse = ", "))
  
  # 如果y列缺失则停止执行
  if ("y" %in% missing_cols) {
    stop("验证集缺少关键列'y'，请检查数据")
  }
  
  # 为缺失列创建空列（除y外）
  for (col in missing_cols) {
    if (col != "y") {
      outtestdata2[[col]] <- NA  # 创建空列
      message("已创建空列: ", col)
    }
  }
}

# 2. 确保列顺序和名称一致
outtestdata2 <- outtestdata2[, names(traindata2)]

# 3. 转换数据类型（基于训练集结构）
# 整数类型列
int_cols <- names(traindata2)[sapply(traindata2, is.integer)]
outtestdata2[int_cols] <- lapply(outtestdata2[int_cols], as.integer)

# 数值类型列
num_cols <- names(traindata2)[sapply(traindata2, is.numeric) & 
                                !names(traindata2) %in% int_cols]
outtestdata2[num_cols] <- lapply(outtestdata2[num_cols], as.numeric)

# 因子类型列（特别是y列）
factor_cols <- names(traindata2)[sapply(traindata2, is.factor)]
for (col in factor_cols) {
  if (col %in% names(outtestdata2)) {
    outtestdata2[[col]] <- factor(outtestdata2[[col]], 
                                  levels = levels(traindata2[[col]]))
  }
}

# 4. 验证结果
cat("\n训练集结构:\n")
str(traindata2)

cat("\n验证集结构:\n")
str(outtestdata2)

# 5. 检查列类型一致性
type_match <- mapply(
  function(train_col, test_col) identical(class(train_col), class(test_col)),
  traindata2, 
  outtestdata2
)

if (!all(type_match)) {
  warning("以下列类型不匹配: ", 
          paste(names(traindata2)[!type_match], collapse = ", "))
}


# 应用模型-预测测试集
predouttest_rf <- final_rf %>%
  predict(new_data = outtestdata2, type = "prob") %>%
  bind_cols(outtestdata2 %>% select(y)) %>%
  mutate(dataset = "outtest") %>%
  mutate(model = "rf")
predouttest_rf

# 评估模型ROC曲线-测试集上
rocouttest_rf <- predouttest_rf %>%
  roc_curve(y, .pred_1, event_level = "second") %>%
  mutate(dataset = "outtest")
autoplot(rocouttest_rf)


# 预测概率+约登法则=预测分类
predouttest_rf2 <- predouttest_rf %>%
  mutate(.pred_class = 
           factor(ifelse(.pred_1 >= yueden_rf, "1", "0")))
predouttest_rf2
# 混淆矩阵
cmtest_rf <- predouttest_rf2 %>%
  conf_mat(truth = y, estimate = .pred_class)
cmtest_rf
autoplot(cmtest_rf, type = "heatmap") +
  scale_fill_gradient(low = "white", high = "skyblue") +
  theme(text = element_text(size = 15))
# 合并指标
eval_outtest_rf <- cmtest_rf %>%
  summary(event_level = "second") %>%
  bind_rows(predouttest_rf %>%
              roc_auc(y, .pred_1, event_level = "second")) %>%
  mutate(dataset = "outtest")
eval_outtest_rf
write.csv(eval_outtest_rf,file="outtest_result.csv")
# 1. 绘制外部验证集ROC曲线（美化版）-----------------------------------------
library(ggplot2)
library(dplyr)
library(yardstick)
library(scales)

# 创建模型标签（使用与参考代码一致的格式）
model_data <- predouttest_rf %>%
  summarise(
    auc = roc_auc_vec(y, .pred_1, event_level = "second") %>% round(3)
  ) %>%
  mutate(
    model = "Random Forest",  # 明确指定模型名称
    model_label = sprintf("%s (AUC = %.3f)", model, auc)
  )

# 准备ROC曲线数据
roc_data <- rocouttest_rf %>%
  mutate(model = "Random Forest") %>%
  left_join(model_data, by = "model")

# 创建自定义颜色方案（使用参考代码相同的颜色）
safe_colors <- brewer_pal(palette = "Set1")(9)[1]  # 使用Set1调色板的第一个颜色

# 生成统一风格的ROC曲线图
# 生成统一风格的ROC曲线图
ggplot(roc_data, aes(x = 1 - specificity, y = sensitivity)) +
  geom_path(aes(color = model_label), linewidth = 1.2) +
  geom_abline(
    slope = 1, intercept = 0, 
    linetype = "dashed", color = "gray40", alpha = 0.7
  ) +
  labs(
    title = "External Validation ROC Curve",
    x = "1 - Specificity (False Positive Rate)",
    y = "Sensitivity (True Positive Rate)",
    color = "Model (AUC)"
  ) +
  scale_color_manual(values = safe_colors) +
  coord_equal() +
  theme_bw(base_size = 12) +
  theme(
    plot.title = element_text(hjust = 0.5, face = "bold", size = 14),
    legend.position = c(0.95, 0.05),  # 右下角位置
    legend.justification = c(1, 0),    # 右下角对齐
    legend.background = element_rect(
      fill = scales::alpha("white", 0.8),  # 明确指定使用 scales::alpha
      color = "grey50", 
      linewidth = 0.5
    ),
    legend.title = element_text(face = "bold", size = 12),
    legend.text = element_text(size = 11),
    legend.key.size = unit(1.5, "lines"),
    panel.grid.minor = element_blank(),
    aspect.ratio = 1  # 确保1:1比例
  )
# 修正后的DCA曲线代码 --------------------------------------------------------
library(dcurves)
library(ggsci)

###DCA曲线
library(tidymodels)
library(dplyr)
library(dcurves)
library(ggplot2)
library(gtsummary)
# 转换为数据框（dcurves包需要）
df <- data.frame(
  RandomForest = predouttest_rf2$.pred_1,
  true_label = factor(predouttest_rf2$y, levels = c(0,1))
)

dca_plot_rf <- df %>%
  dca(true_label ~ RandomForest, data = .) %>%
  plot(smooth = TRUE, show_ggplot_code = FALSE) +
  theme(
    axis.title.x = element_text(size = 16, face = "bold"),  # 加粗加大X轴标题
    axis.title.y = element_text(size = 16, face = "bold"),  # 加粗加大Y轴标题
    axis.text = element_text(size = 12),                   # 加大刻度标签
    # 图例调整
    legend.position = c(0.95, 0.95),  # 位置（右上角内部）
    legend.justification = c(1, 1),   # 对齐点（右上角）
    legend.text = element_text(size = 14),      # 图例文本大小
    legend.title = element_text(size = 14, face = "bold"),  # 图例标题大小
    legend.key.width = unit(1.5, "cm"),        # 图例键宽度
    legend.key.height = unit(0.8, "cm"),        # 图例键高度
    legend.background = element_rect(fill = "white", colour = "black")  # 添加背景
  ) +
  labs(x = "Threshold Probability", y = "Net Benefit") +
  # 使用rel()动态调整尺寸 (替代方案)
  guides(
    colour = guide_legend(override.aes = list(size = 1.5))  # 加大图例中的线条宽度
  )

print(dca_plot_rf)
#——————————校准
# 加载必要的包
library(ggplot2)
library(dplyr)

# 假设你的预测结果存储在名为predtestdata的列表中
# 转换为数据框
df <- data.frame(
  pred_prob = predouttest_rf2$.pred_1,
  actual = as.numeric(as.character(predouttest_rf2$y))  # 确保实际结果是数值型
)

# 创建分箱（将预测概率分成10个等宽区间）
df <- df %>%
  mutate(pred_bin = cut(pred_prob, 
                        breaks = seq(0, 1, by = 0.1), 
                        include.lowest = TRUE))

# 计算每个分箱的校准统计量
calibration_df <- df %>%
  group_by(pred_bin) %>%
  summarise(
    mean_pred = mean(pred_prob),           # 分箱内平均预测概率
    mean_actual = mean(actual),             # 分箱内实际事件发生率
    n = n(),                               # 分箱内的样本数
    se = sqrt(mean_actual * (1 - mean_actual) / n),  # 标准误
    lower = pmax(mean_actual - 1.96 * se, 0),  # 95%置信区间下界
    upper = pmin(mean_actual + 1.96 * se, 1)   # 95%置信区间上界
  ) %>%
  na.omit()

# 绘制校准曲线
ggplot(calibration_df, aes(x = mean_pred, y = mean_actual)) +
  # 添加理想校准线（对角线）
  geom_abline(intercept = 0, slope = 1, linetype = "dashed", color = "gray50") +
  
  # 绘制点图（点大小反映样本量）
  geom_point(aes(size = n), color = "dodgerblue4", alpha = 0.8) +
  
  # 添加误差线（95%置信区间）
  geom_errorbar(aes(ymin = lower, ymax = upper), width = 0.02, color = "dodgerblue3") +
  
  # 添加连接线
  geom_line(color = "dodgerblue2", linewidth = 0.8) +
  
  # 调整点的大小范围
  scale_size_continuous(range = c(2, 8)) +
  
  # 设置坐标轴范围
  xlim(0, 0.6) + ylim(0, 1) +
  
  # 添加标题和标签
  labs(
    title = "Model Calibration Curve",  # 模型校准曲线  # 预测概率 vs 实际事件发生率
    x = "Predicted Probability (Binned Average)",  # 预测概率（分箱平均值）
    y = "Observed Event Rate",  # 实际事件发生率
    size = "Sample Size"  # 样本量
  ) +
  
  # 美化主题
  theme_minimal(base_size = 13) +
  theme(
    plot.title = element_text(hjust = 0.5, face = "bold"),
    plot.subtitle = element_text(hjust = 0.5, color = "gray40"),
    legend.position = "bottom",
    panel.grid.minor = element_blank()
  )
####################################
########校准曲线
# 加载必要的包
library(ggplot2)
library(dplyr)

# 假设你的预测结果存储在名为predtestdata的列表中
# 转换为数据框
df <- data.frame(
  pred_prob = predtest_rf2$.pred_1,
  actual = as.numeric(as.character(predtest_rf2$y))  # 确保实际结果是数值型
)

# 创建分箱（将预测概率分成10个等宽区间）
df <- df %>%
  mutate(pred_bin = cut(pred_prob, 
                        breaks = seq(0, 1, by = 0.1), 
                        include.lowest = TRUE))

# 计算每个分箱的校准统计量
calibration_df <- df %>%
  group_by(pred_bin) %>%
  summarise(
    mean_pred = mean(pred_prob),           # 分箱内平均预测概率
    mean_actual = mean(actual),             # 分箱内实际事件发生率
    n = n(),                               # 分箱内的样本数
    se = sqrt(mean_actual * (1 - mean_actual) / n),  # 标准误
    lower = pmax(mean_actual - 1.96 * se, 0),  # 95%置信区间下界
    upper = pmin(mean_actual + 1.96 * se, 1)   # 95%置信区间上界
  ) %>%
  na.omit()

# 绘制校准曲线
ggplot(calibration_df, aes(x = mean_pred, y = mean_actual)) +
  # 添加理想校准线（对角线）
  geom_abline(intercept = 0, slope = 1, linetype = "dashed", color = "gray50") +
  
  # 绘制点图（点大小反映样本量）
  geom_point(aes(size = n), color = "dodgerblue4", alpha = 0.8) +
  
  # 添加误差线（95%置信区间）
  geom_errorbar(aes(ymin = lower, ymax = upper), width = 0.02, color = "dodgerblue3") +
  
  # 添加连接线
  geom_line(color = "dodgerblue2", linewidth = 0.8) +
  
  # 调整点的大小范围
  scale_size_continuous(range = c(2, 8)) +
  
  # 设置坐标轴范围
  xlim(0, 0.6) + ylim(0, 1) +
  
  # 添加标题和标签
  labs(
    title = "Model Calibration Curve",  # 模型校准曲线  # 预测概率 vs 实际事件发生率
    x = "Predicted Probability (Binned Average)",  # 预测概率（分箱平均值）
    y = "Observed Event Rate",  # 实际事件发生率
    size = "Sample Size"  # 样本量
  ) +
  
  # 美化主题
  theme_minimal(base_size = 13) +
  theme(
    plot.title = element_text(hjust = 0.5, face = "bold"),
    plot.subtitle = element_text(hjust = 0.5, color = "gray40"),
    legend.position = "bottom",
    panel.grid.minor = element_blank()
  )
###########################################################
###DCA曲线
library(tidymodels)
library(dplyr)
library(dcurves)
library(ggplot2)
library(gtsummary)
# 转换为数据框（dcurves包需要）
df <- data.frame(
  RandomForest = predtest_rf2$.pred_1,
  true_label = factor(predtest_rf2$y, levels = c(0,1))
)

dca_plot_rf <- df %>%
  dca(true_label ~ RandomForest, data = .) %>%
  plot(smooth = TRUE, show_ggplot_code = FALSE) +
  theme(
    axis.title.x = element_text(size = 16, face = "bold"),  # 加粗加大X轴标题
    axis.title.y = element_text(size = 16, face = "bold"),  # 加粗加大Y轴标题
    axis.text = element_text(size = 12),                   # 加大刻度标签
    # 图例调整
    legend.position = c(0.95, 0.95),  # 位置（右上角内部）
    legend.justification = c(1, 1),   # 对齐点（右上角）
    legend.text = element_text(size = 14),      # 图例文本大小
    legend.title = element_text(size = 14, face = "bold"),  # 图例标题大小
    legend.key.width = unit(1.5, "cm"),        # 图例键宽度
    legend.key.height = unit(0.8, "cm"),        # 图例键高度
    legend.background = element_rect(fill = "white", colour = "black")  # 添加背景
  ) +
  labs(x = "Threshold Probability", y = "Net Benefit") +
  # 使用rel()动态调整尺寸 (替代方案)
  guides(
    colour = guide_legend(override.aes = list(size = 1.5))  # 加大图例中的线条宽度
  )

print(dca_plot_rf)

################################################
############################################################
####SHAP
readRDS("xgb_model.rds")->final_rf2
# 安装并加载shapviz包
if (!require("shapviz")) install.packages("shapviz")
library(shapviz)
library(ggplot2)
library(rf)

# 1. 获取模型的特征名
model_feature_names <- final_rf2$feature_names

# 2. 准备特征矩阵 - 确保使用与模型相同的特征名
features_original <- as.matrix(traindata2[, -1])

colnames(features_original) <- model_feature_names

# 3. 定义变量名映射（使用模型的特征名）
# 定义变量名映射（使用模型的特征名）
var_names <- c(
  "Oxygenation_Index" = "Oxygenation Index",
  "O2_Sat" = "Oxygen Saturation",
  "Uric_Acid" = "Uric Acid",
  "Eosinophil_Percent" = "Eosinophil Percent",
  "PCO2" = "PCO2",
  "RBC" = "RBC",
  "ALP" = "ALP",
  "Pneumonia" = "Pneumonia",
  "Albumin" = "Albumin",
  "RDW" = "RDW",
  "Monocyte_Percent" = "Monocyte Percent",
  "WBC" = "WBC",
  "Hypertension_X1" = "Hypertension",
  "Lymphocyte_Percent" = "Lymphocyte Percent",
  "Direct_Bilirubin" = "Direct Bilirubin",
  "Urea" = "Urea",
  "Age" = "Age",
  "Platelet_Count" = "Platelet Count",
  "Gender_X1" = "Male",
  "Cancer_X1" = "Cancer",
  "Pneumonia_X1"="Pneumonia",
  "Stroke_X1" = "Stroke",
  "COPD_X1" = "COPD"
)
library(randomForest)
library(fastshap)
library(shapviz)

# 1. 准备数据（假设traindata2包含特征和响应变量）
features_original <- traindata2[, !names(traindata2) %in% "y"]
response <- as.factor(traindata2$y)  # 因子化响应变量

# 2. 创建预测函数（关键步骤）
pred_wrapper <- function(object, newdata) {
  predict(object, newdata, type = "prob")[, 2]  # 获取阳性概率
}

# 3. 计算SHAP值（可能需要较长时间）
set.seed(123)  # 保证可重复性
shap_values <- fastshap::explain(
  final_rf2,
  X = features_original,
  pred_wrapper = pred_wrapper,
  nsim = 10  # 蒙特卡洛模拟次数，可调整
)

# 4. 创建shapviz对象
shap_rf <- shapviz(shap_values, X = features_original)

# 5. 应用新的变量名到SHAP对象
colnames(shap_rf$S) <- ifelse(
  colnames(shap_rf$S) %in% names(var_names),
  var_names[colnames(shap_rf$S)],
  colnames(shap_rf$S)
)

colnames(shap_rf$X) <- ifelse(
  colnames(shap_rf$X) %in% names(var_names),
  var_names[colnames(shap_rf$X)],
  colnames(shap_rf$X)
)

# 6. 自定义主题和颜色方案
my_theme <- function() {
  theme_bw(base_size = 12) +
    theme(
      plot.title = element_text(size = 14, face = "bold", hjust = 0.5),
      axis.title = element_text(size = 12, face = "bold"),
      axis.text = element_text(size = 10),
      legend.title = element_text(size = 10, face = "bold"),
      legend.text = element_text(size = 9),
      panel.grid.major = element_line(color = "grey90", size = 0.2),
      panel.grid.minor = element_blank()
    )
}

# 自定义颜色方案
positive_color <- "red"  # 红色
negative_color <- "blue"  # 蓝绿色
feature_color <- "#1A535C"   # 深蓝绿色

# 7. 绘制单个样本瀑布图（强制使用自定义颜色）
waterfall_plot <- sv_waterfall(shap_rf, row_id = 6,max_display = Inf) +
  ggtitle("Individual Prediction Explanation - Waterfall Plot") +
  scale_fill_manual(
    values = c(positive_color, negative_color),
    labels = c("Increases Risk", "Decreases Risk")
  ) +
  labs(x = "Feature", y = "Contribution to SHAP Value") +
  my_theme()

# 强制覆盖默认颜色
waterfall_plot$layers[[1]]$aes_params$fill <- waterfall_plot$layers[[1]]$aes_params$fill
###过滤
waterfall_plot_filtered <- waterfall_plot +
  scale_y_discrete(
    limits = function(levels) levels[levels != "HTN_total_X2"]
  )
print(waterfall_plot_filtered)

# 8. 单个样本力图（强制使用自定义颜色）
# 正确的sv_force调用方式 - 使用有效的参数
force_plot <- sv_force(
  object = shap_rf,
  row_id = 6,
  max_display = Inf,
  fill_colors = c(positive_color, negative_color),  # 红色和绿色
  # format_fun = function(z) prettyNum(z, digits = 3, scientific = FALSE), # 移除无效参数
  bar_label = "Increases Risk",  # 正SHAP值标签
  bar_label_ns = "Decreases Risk",  # 负SHAP值标签
  bar_label_size = 6,
  show_annotation = TRUE,
  annotation_size = 6
) +
  ggtitle("Individual Prediction Explanation - Force Plot") +
  my_theme()
force_plot_filtered <- force_plot +
  scale_y_discrete(
    limits = function(levels) levels[levels != "HTN_total_X2"]
  )
# 显示图形
print(force_plot_filtered)

# 9. 变量重要性蜂群图（美化版）
beeswarm_plot <- sv_importance(shap_rf, kind = "beeswarm",max_display = Inf) +
  ggtitle("Feature Importance Distribution") +
  scale_color_gradientn(
    colours = c(negative_color, feature_color, positive_color),
    guide = guide_colorbar(title = "Feature Value")
  ) +
  labs(x = "Mean |SHAP Value|", y = "Feature") +
  my_theme()

print(beeswarm_plot)
##隐藏种族
beeswarm_plot_filtered <- beeswarm_plot +
  scale_y_discrete(
    limits = function(levels) levels[levels != "HTN_total_X2"]
  )

print(beeswarm_plot_filtered)
# 10. 变量重要性柱状图（美化版）
bar_plot <- sv_importance(shap_rf,max_display = Inf) +
  ggtitle("Feature Importance Ranking") +
  geom_col(fill =" blue", alpha = 0.8) +
  labs(x = "Mean |SHAP Value|", y = "Feature") +
  my_theme()
bar_plot_filtered <- bar_plot +
  scale_y_discrete(
    limits = function(levels) levels[levels != "HTN_total_X2"]
  )
print(bar_plot_filtered)
###########移除种族
bar_plot + 
  scale_y_discrete(limits = function(x) x[x != "Ethnicity Other"])
# 11. 单个变量依赖图（美化版）
dependence_plot <- sv_dependence(shap_rf, "Age", alpha = 0.7, size = 2, color_var = NULL) +
  ggtitle("Effect of Age on Prediction") +
  geom_point(color = positive_color, alpha = 0.6) +
  geom_smooth(color = feature_color, size = 1.2, se = FALSE, method = "loess") +
  labs(x = "Age", y = "SHAP Value") +
  my_theme()

print(dependence_plot)

# 12. 多个变量偏相关依赖图（美化版）
multi_dependence_plot <- sv_dependence(shap_rf, v = c("Age"), alpha = 0.7, size = 1.5) +
  ggtitle("Feature Dependencies") +
  geom_point(aes(color = value), alpha = 0.6) +
  geom_smooth(aes(group = 1), color = feature_color, size = 1.2, se = FALSE) +
  scale_color_gradientn(
    colours = c(negative_color, feature_color, positive_color),
    guide = guide_colorbar(title = "Feature Value")
  ) +
  labs(x = "Feature Value", y = "SHAP Value") +
  facet_wrap(~ variable, scales = "free_x") +
  my_theme()

print(multi_dependence_plot)

# 13. 保存所有图形
ggsave("shap_waterfall.png", waterfall_plot, width = 10, height = 6, dpi = 300)
ggsave("shap_force.png", force_plot, width = 10, height = 6, dpi = 300)
ggsave("shap_beeswarm.png", beeswarm_plot, width = 9, height = 7, dpi = 300)
ggsave("shap_importance.png", bar_plot, width = 9, height = 7, dpi = 300)
ggsave("shap_dependence.png", dependence_plot, width = 9, height = 7, dpi = 300)
ggsave("shap_multi_dependence.png", multi_dependence_plot, width = 10, height = 8, dpi = 300)
##########################################################################
saveRDS(final_rf2,file="RF.rds")
