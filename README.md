# 超大样本MNLogit模型估计工具

`LMNLogit.py` 提供了一个面向超大样本、超多选项场景的多项 Logit 模型估计器，既适合处理个体选择数据，也适合聚合选择集计数据。典型应用包括目的地选择、交通方式选择、区位选择、市场份额预测等多备选项选择问题。

LMNLogit特别适合传统多项 Logit 包或库难以处理的超大样本或超多选项的情况。例如，在大数据场景中，样本量可能达到成百上千万；在空间选择问题中，一个大城市可能有几千个备选目的地。传统建模工具通常需要把数据展开成长表或 spreadsheet 形式，每个样本和每个备选项都要形成一行记录，这会产生大量重复信息，导致输入数据体积急剧膨胀，超出内存或软件输入容量。`LMNLogit` 直接使用矩阵形式的 `Y_matrix`、`AV_matrix`、`X1_matrix_arr` 和 `X2_arr`，能够减少重复输入，更适合这类大规模选择模型估计。

同时，`LMNLogit` 也可以用于小样本场景，例如 SP 问卷、实验选择数据或教学演示数据。只要按照本文档准备对应矩阵，就可以使用同一套接口完成估计。

使用时只需要把 `LMNLogit.py` 放在当前 Python 工作目录或项目路径中，然后：

```python
import LMNLogit as lml
```

模块中的模型类是：

```python
model = lml.LMNLogit()
```

## 依赖环境

需要安装以下 Python 包：

```bash
pip install numpy pandas scipy
```

代码使用：

- `numpy` 进行矩阵计算
- `pandas` 输出模型结果表
- `scipy.stats` 计算参数显著性检验的 p-value

## 模型形式

该模型估计的是多项 Logit 模型。对于第 `i` 行观测和第 `j` 个备选项，效用函数为：

```text
V_ij = beta_1 * X1_1ij + beta_2 * X1_2ij + ... + gamma_1 * X2_j1 + gamma_2 * X2_j2 + ...
```

其中：

- `X1_matrix_arr` 表示随 `i` 和 `j` 同时变化的变量，例如从出发地 `i` 到目的地 `j` 的距离、时间、费用等。
- `X2_arr` 表示只随备选项 `j` 变化的属性，例如目的地人口、岗位数量、商业面积、服务设施数量等。
- `AV_matrix` 表示备选项是否可用。不可用备选项不会参与概率归一化。

选择概率为：

```text
P_ij = exp(V_ij) / sum over available alternatives exp(V_ij)
```

模型通过最小化负对数似然函数来估计参数。

## 数据矩阵说明

假设：

- `i` 表示观测行数，或者 OD 起点数量，或者个体数量
- `j` 表示备选项数量
- `m` 表示 `X1` 类型变量数量
- `k` 表示 `X2` 类型变量数量

### 1. Y_matrix

`Y_matrix` 是实际选择结果矩阵，形状必须是：

```text
(i, j)
```

它有两种常见用法。

个体选择数据：

```python
Y_matrix = np.array([
    [1, 0, 0],
    [0, 1, 0],
    [0, 0, 1],
])
```

每一行代表一个个体，每行通常只有一个 `1`。

聚合选择计数数据：

```python
Y_matrix = np.array([
    [10, 3, 0],
    [2, 15, 4],
    [0, 6, 12],
])
```

每一行可以表示一个起点、一个群体或一个市场单元；每个元素表示该行中选择某个备选项的人数或次数。

要求：

- 不能有负数。
- 如果 `Y_matrix[i, j] > 0`，则 `AV_matrix[i, j]` 必须大于 0。

### 2. AV_matrix

`AV_matrix` 是可用性矩阵，形状必须是：

```text
(i, j)
```

推荐使用 0/1 矩阵：

```python
AV_matrix = np.array([
    [1, 1, 0],
    [1, 1, 1],
    [0, 1, 1],
])
```

含义：

- `1` 表示该备选项对该行观测可用。
- `0` 表示该备选项不可用。

每一行至少要有一个可用备选项。

### 3. X1_matrix_arr

`X1_matrix_arr` 存放矩阵形式的解释变量，形状必须是：

```text
(m, i, j)
```

例如有一个变量 `travel_time`，表示从 `i` 到 `j` 的出行时间，则：

```python
X1_matrix_arr = np.array([
    travel_time_matrix
])
```

如果有两个变量，例如 `travel_time` 和 `travel_cost`：

```python
X1_matrix_arr = np.array([
    travel_time_matrix,
    travel_cost_matrix,
])
```

其中每个矩阵的形状都必须是 `(i, j)`。

对应的变量名写在：

```python
X1_names = ["travel_time", "travel_cost"]
```

如果没有 `X1` 变量，可以传入：

```python
X1_matrix_arr = []
X1_names = []
```

### 4. X2_arr

`X2_arr` 存放备选项自身属性，形状必须是：

```text
(j, k)
```

例如有 3 个备选项，每个备选项有两个属性 `jobs` 和 `area`：

```python
X2_arr = np.array([
    [1000, 3.2],
    [2500, 5.1],
    [800,  2.4],
])
```

对应变量名：

```python
X2_names = ["jobs", "area"]
```

如果没有 `X2` 变量，可以传入：

```python
X2_arr = []
X2_names = []
```

## 最小完整示例

下面示例构造了一个很小的聚合选择数据集。共有 4 行观测、3 个备选项、1 个 OD 矩阵变量、1 个备选项属性变量。

```python
import numpy as np
import LMNLogit as lml

# Observed choices or aggregate counts, shape (i, j)
Y_matrix = np.array([
    [10, 0, 0],
    [0, 8, 0],
    [0, 0, 6],
    [3, 4, 2],
], dtype=float)

# Availability matrix, shape (i, j)
AV_matrix = np.ones_like(Y_matrix)

# One matrix-form variable, shape (m, i, j)
# Here it can be interpreted as cost, distance, or travel impedance.
X1_matrix_arr = np.array([
    [
        [0.1, 1.0, 2.0],
        [1.2, 0.2, 1.5],
        [2.0, 1.0, 0.1],
        [0.4, 0.7, 1.1],
    ]
], dtype=float)

# One alternative-level attribute, shape (j, k)
X2_arr = np.array([
    [1.0],
    [1.5],
    [2.0],
], dtype=float)

X1_names = ["cost"]
X2_names = ["attr"]

model = lml.LMNLogit()

model.fit(
    Y_matrix=Y_matrix,
    AV_matrix=AV_matrix,
    X1_matrix_arr=X1_matrix_arr,
    X2_arr=X2_arr,
    X1_names=X1_names,
    X2_names=X2_names,
    fit_method="hessian",
    alpha=0.2,
    max_iteration=100,
    threshold=100,
)

print(model.summary_model)
print(model.summary_parameters)
print(model.prediction_matrix)
print(model.prediction_agg)
```

## fit 方法参数

`fit()` 是模型估计的主函数：

```python
model.fit(
    Y_matrix,
    AV_matrix,
    X1_matrix_arr,
    X2_arr,
    X1_names,
    X2_names,
    initial_weights=[],
    verbos=False,
    alpha=1.0,
    alpha_step=0.01,
    max_iteration=1000,
    fit_method="hessian",
    threshold=100.0,
)
```

参数说明：

| 参数 | 类型 | 说明 |
| --- | --- | --- |
| `Y_matrix` | array-like | 实际选择矩阵，形状 `(i, j)` |
| `AV_matrix` | array-like | 可用性矩阵，形状 `(i, j)` |
| `X1_matrix_arr` | array-like | 矩阵形式变量，形状 `(m, i, j)` |
| `X2_arr` | array-like | 备选项属性变量，形状 `(j, k)` |
| `X1_names` | list[str] | `X1_matrix_arr` 中各变量名称 |
| `X2_names` | list[str] | `X2_arr` 中各变量名称 |
| `initial_weights` | list or ndarray | 初始参数，长度必须等于 `len(X1_names) + len(X2_names)` |
| `verbos` | bool | 是否打印每轮迭代信息。注意参数名当前代码中拼写为 `verbos` |
| `alpha` | float | 初始步长或 Newton 更新缩放系数。模型无法收敛或更新震荡时，可以适当减小 |
| `alpha_step` | float | 自适应步长调整幅度。模型无法收敛或估计过程不稳定时，可以适当减小 |
| `max_iteration` | int | 最大迭代次数 |
| `fit_method` | str | `"hessian"` 或 `"gradient"` |
| `threshold` | float | 收敛阈值，使用梯度平方范数判断 |

### alpha 和 alpha_step

`alpha` 控制每次参数更新的基础幅度。在 `fit_method="hessian"` 时，它相当于 Newton-style 更新的缩放系数；在 `fit_method="gradient"` 时，它影响梯度下降的初始步长。

`alpha_step` 控制自适应学习率的调整速度。代码会根据前后两次梯度方向是否一致来增大或减小每个参数的学习率。

如果模型无法收敛、负对数似然或梯度下降过程明显震荡，或者参数更新幅度过大，可以尝试减小这两个参数。例如：

```python
model.fit(
    Y_matrix,
    AV_matrix,
    X1_matrix_arr,
    X2_arr,
    X1_names,
    X2_names,
    alpha=0.2,
    alpha_step=0.005,
)
```

对于超大样本或变量尺度差异很大的数据，较小的 `alpha` 和 `alpha_step` 往往更稳，但也会估计的更慢。

### verbos

当 `verbos=True` 时，模型会在每次迭代时打印梯度下降过程中的诊断信息，包括梯度平方、最大参数更新量、对应参数位置和当前最大学习率。例如：

```python
model.fit(
    Y_matrix,
    AV_matrix,
    X1_matrix_arr,
    X2_arr,
    X1_names,
    X2_names,
    verbos=True,
)
```

这对超大样本、超多选项模型尤其有用。因为这类模型每次迭代可能都很慢，打开 `verbos` 可以帮助使用者提前观察估计过程是否正常，例如梯度是否下降、参数更新是否爆炸、学习率是否异常，从而不必等到长时间运行结束后才发现模型设置或数据输入有问题。

## 优化方法

### Hessian 方法

```python
fit_method="hessian"
```

这是默认方法。它使用 Hessian 矩阵进行 Newton-style 更新，一般收敛较快，但当参数数量较多或样本矩阵很大时会比较慢。

适合：

- 参数数量较少
- 希望较快达到高精度
- Hessian 矩阵可以稳定求解

### Gradient 方法

```python
fit_method="gradient"
```

该方法使用带 momentum 的梯度下降。它不需要每轮计算 Hessian，因此在参数较多或 Hessian 计算很贵时可能更合适，但通常需要更多迭代。

适合：

- 数据量大
- 参数多
- Hessian 方法太慢或不稳定

## 输出结果

拟合完成后，模型会生成以下主要属性。

### 1. model.summary_model

模型整体结果表，是一个 `pandas.DataFrame`。

常见字段包括：

| item | 说明 |
| --- | --- |
| `iteration` | 实际迭代次数 |
| `ODshape` | `Y_matrix` 的形状 |
| `sample_num` | 总选择数，即 `Y_matrix.sum()` |
| `fit_method` | 使用的估计方法 |
| `neg_logLikelihood_L0` | 空模型负对数似然 |
| `neg_logLikelihood_model` | 当前模型负对数似然 |
| `logLikelihood_ratio` | 模型负对数似然与空模型负对数似然之比 |
| `rho_squared` | McFadden pseudo R-squared |
| `rho_squared_bar` | 调整后的 pseudo R-squared |
| `Akaike_information_criterion` | AIC |
| `Bayesian_information_criterion` | BIC |
| `accuracy` | 预测选择与真实选择的匹配程度 |
| `Pearson_corr_agg_choice_set` | 真实聚合选择量与预测聚合选择量之间的 Pearson 相关系数 |
| `final_gradient^2` | 最终梯度平方范数 |

查看方式：

```python
print(model.summary_model)
```

### 2. model.summary_parameters

参数估计结果表，是一个 `pandas.DataFrame`。

列包括：

| 列名 | 说明 |
| --- | --- |
| `estimation` | 参数估计值 |
| `std err` | 标准误 |
| `T` | 检验统计量，等于估计值除以标准误 |
| `p-value` | 双侧 p-value，使用大样本正态近似 |

查看方式：

```python
print(model.summary_parameters)
```

解释示例：

- 如果 `cost` 的估计值为负，表示成本越高，被选择概率越低。
- 如果 `jobs` 的估计值为正，表示岗位数量越多，被选择概率越高。
- `p-value` 越小，说明该参数在统计上越显著。

### 3. model.prediction_matrix

预测选择矩阵，形状为：

```text
(i, j)
```

每一行的总和等于该行的实际选择总量 `Y_matrix.sum(axis=1)`。

查看方式：

```python
print(model.prediction_matrix)
```

### 4. model.prediction_agg

各备选项的聚合预测选择量，形状为：

```text
(j,)
```

查看方式：

```python
print(model.prediction_agg)
```

## 单独计算概率

拟合完成后，可以直接计算当前参数下的选择概率：

```python
P = model.cal_Probt()
print(P)
```

`P` 的形状是 `(i, j)`。每一行在可用备选项上的概率和应为 1，不可用备选项概率为 0。

## 单独预测聚合选择

`predict_agg()` 使用当前模型中的概率矩阵进行聚合预测：

```python
Y_individuals = Y_matrix.sum(axis=1)
prediction_matrix, prediction_agg = model.predict_agg(Y_individuals)
```

其中：

- `Y_individuals` 是每一行的总人数或总选择次数，形状为 `(i,)`。
- `prediction_matrix` 是分配到各备选项上的预测数量，形状为 `(i, j)`。
- `prediction_agg` 是各备选项的总预测数量，形状为 `(j,)`。

## 使用个体选择数据

如果每一行是一个个体，可以让 `Y_matrix` 每行只有一个 `1`：

```python
Y_matrix = np.array([
    [1, 0, 0],
    [0, 1, 0],
    [0, 1, 0],
    [0, 0, 1],
], dtype=float)
```

这种情况下，`cal_accuracy()` 会把每行预测为概率最高的备选项，并计算分类准确率。

## 使用聚合选择数据

如果每一行是一个区域、OD 起点或群体，可以让每行包含计数：

```python
Y_matrix = np.array([
    [120, 30, 5],
    [20, 180, 40],
    [0, 50, 90],
], dtype=float)
```

这种情况下，模型会按照预测概率把每行总人数分配到各备选项，并计算聚合层面的预测精度。

## 没有 X1 或 X2 变量时的写法

只有 `X2` 变量，没有 `X1` 变量：

```python
X1_matrix_arr = []
X1_names = []
```

只有 `X1` 变量，没有 `X2` 变量：

```python
X2_arr = []
X2_names = []
```

至少应提供一种解释变量。虽然代码允许其中一种为空，但如果两类变量都为空，模型没有可估计参数，结果没有实际意义。

## 数据准备建议

### 1. 变量尺度

建议对尺度差异很大的变量进行标准化或缩放。例如：

```python
travel_time = travel_time / 60
jobs = jobs / 10000
```

这可以改善收敛稳定性，也能减少 Hessian 病态问题。

### 2. 避免完全共线

如果某些变量是线性组合，Hessian 可能接近奇异，标准误会不可靠。

常见问题包括：

- 同时放入多个完全重复的变量
- 某个 `X2` 变量对所有备选项完全相同
- 加入完整的一组备选项虚拟变量，但没有省略基准项

### 3. 检查可用性矩阵

`AV_matrix` 每一行至少要有一个可用备选项。如果某行全为 0，模型无法为这一行计算概率。

同时，如果某个备选项不可用，则对应的实际选择必须为 0。

### 4. 检查选择结果

`Y_matrix` 中不应出现负数。对于个体数据，每行通常应只有一个 `1`。对于聚合数据，每行可以有多个非零计数。

## 常见错误

### ValueError: AV_matrix must have the same shape as Y_matrix

原因：`AV_matrix` 和 `Y_matrix` 形状不一致。

检查：

```python
print(Y_matrix.shape)
print(AV_matrix.shape)
```

### ValueError: X1_matrix_arr must have shape (len(X1_names), i, j)

原因：`X1_matrix_arr` 的维度不符合要求。

如果有 `m` 个 `X1` 变量，每个变量都必须是 `(i, j)` 矩阵，整体堆叠后必须是 `(m, i, j)`。

### ValueError: X2_arr must have shape (j, len(X2_names))

原因：`X2_arr` 的行数必须等于备选项数量 `j`，列数必须等于 `X2_names` 的长度。

### ValueError: positive choices in Y_matrix must be available in AV_matrix

原因：某个位置 `Y_matrix[i, j] > 0`，但 `AV_matrix[i, j] <= 0`。

这表示数据中有人选择了一个不可用备选项，需要检查数据或可用性定义。

### ValueError: max_iteration arrived! estimation failed to converge!

原因：模型在最大迭代次数内没有达到 `threshold`。

可以尝试：

- 增大 `max_iteration`
- 调整 `alpha`
- 调整 `threshold`
- 对变量进行缩放
- 改用 `fit_method="gradient"`
- 检查变量是否共线或尺度过大

### Hessian matrix is ill-conditioned

这是 warning，不一定会中断运行，但说明 Hessian 矩阵病态，标准误可能不可靠。

建议检查：

- 是否存在共线变量
- 是否有尺度极端大的变量
- 是否某些备选项选择量过少
- 是否模型参数过多

## 结果解释提醒

### 参数符号

参数符号表示变量对效用的方向影响：

- 正参数：变量越大，该备选项效用越高，被选择概率越高。
- 负参数：变量越大，该备选项效用越低，被选择概率越低。

### 参数大小

参数大小和变量尺度有关。不同变量的系数不能直接比较大小，除非变量经过相同方式标准化。

### p-value

当前代码使用大样本正态近似计算双侧 p-value。对于非常小的样本，显著性检验结果应谨慎解释。

### rho_squared

`rho_squared` 是离散选择模型常用的 pseudo R-squared，不等同于线性回归中的 R-squared。它通常不会非常接近 1。

## 建议的工作流程

1. 准备 `Y_matrix` 和 `AV_matrix`，确认形状都是 `(i, j)`。
2. 准备 `X1_matrix_arr`，确认形状是 `(m, i, j)`。
3. 准备 `X2_arr`，确认形状是 `(j, k)`。
4. 对尺度很大的变量进行缩放。
5. 先用 `fit_method="hessian"` 估计。
6. 查看 `model.summary_model` 和 `model.summary_parameters`。
7. 如果出现 Hessian warning 或不收敛，检查变量共线和数据尺度。
8. 使用 `model.prediction_agg` 检查聚合预测效果。

## 完整调用模板

```python
import numpy as np
import LMNLogit as lml

# Prepare your own matrices here.
Y_matrix = ...
AV_matrix = ...
X1_matrix_arr = ...
X2_arr = ...
X1_names = [...]
X2_names = [...]

model = lml.LMNLogit(modelname="my_mnl_model")

model.fit(
    Y_matrix=Y_matrix,
    AV_matrix=AV_matrix,
    X1_matrix_arr=X1_matrix_arr,
    X2_arr=X2_arr,
    X1_names=X1_names,
    X2_names=X2_names,
    initial_weights=[],
    verbos=True,
    alpha=1.0,
    alpha_step=0.01,
    max_iteration=1000,
    fit_method="hessian",
    threshold=100.0,
)

print(model.summary_model)
print(model.summary_parameters)

probability = model.cal_Probt()
prediction_matrix = model.prediction_matrix
prediction_agg = model.prediction_agg
```
