<h1 align="center">PREDICTIVE ERROR COMPENSATED NEURAL NETWORKS (PECNET)</h1>

**PECNET** is an innovative artificial neural network arhitecture that addresses the issue of overfitting by training the data separately in cascaded networks based on different frequency bands and types, utilizing the remaining errors of each network instead of utilizing outputs as the target label. In the PECNET architecture, data is fed into the networks with a low-frequency band in a wide time window, and the subsequent network is trained with narrower time windows and high-frequency data while utilizing the error from the previous low-frequency network. This approach enhances the orthogonality of data characteristics across time windows and improves prediction performance as additional networks are added, reducing the likelihood of overfitting. Additionally, by applying wavelet transform to the various frequency components of each network, it is possible to distinguish and extract the variety of patterns present in the data with the analysis at different levels of time and frequency resolution. These procedures can be followed in Figure 1.



![Figure 1](https://github.com/user-attachments/assets/373d9352-fb7d-4641-b709-efb461cbef9e)
<p align="center"><em>Figure 1: PECNET Architecture</em></p>

## Core Concepts

### 🔴 Cascaded NNs with Residual Errors
### 🔵 Using Different Frequency Bands Hierarchically 
### 🟢 Wavelet Transformation as a Feature Selection Mechanism
### 🟡 Adaptive Normalization for Nonstationary Cases
### 🟤 Data Fusion in an Orthonogal Manner

<h1 align="center">SIMPLE USAGE SCENARIO</h1>
The following diagram outlines the solution steps to be followed from start to finish for a time series forecasting task, along with the corresponding code equivalents in the framework. Assuming that the framework installation is successfully completed and the data is correctly transferred to the software environment, this basic code flow demonstrates how to implement the PECNET model for many time series forecasting tasks.
<br>
<br>
In the outlined flow, univariate Apple stock data (aapl_prices) is used. This flow needs to be modified for two different scenarios:
<br>
<br>
1. When the target data is different from the input data, the target data should also be processed with the preprocess() function and then provided to the variable network in step 3.
<br>
<br>
2. For a multivariate time series, training should initially be completed using a univariate network with the feature of the input data that has the highest correlation with the target data. Then, during training, the errors generated should be accessed using the <em>get_target_values_for_current_variable_network()</em> function under the Pecnet class (example4.py shows this flow), and a second variable network should be added using the second feature of the data that has the highest correlation with these errors. The target data for this network should be the aforementioned errors. This procedure should be repeated until no more correlation is found or until prediction performance deteriorates.
<br>
<br>
<br>

![pecnet_flow](https://github.com/pecnet/pecnetframework/assets/156237148/fa0106dd-a7d1-4cac-b6ec-45f74b141068)

## Workflow

Every example follows the same steps:

1. Call `DataPreprocessor().reset()` before starting a model. `DataPreprocessor` is one shared object, and the trained model reads it while predicting, so one model per process is supported.
2. Preprocess the target first, under its own `profile` with `fit=True`. The first profile fitted after a reset is the target profile: it defines the labels (`y_train`, `y_test`), the training and test split, and how the forecast is returned to the target's units.
3. Preprocess every input series under its own profile with `fit=True`. Each series may have its own sampling periods, statistics, wavelet, sequence size, stride and scaling, but it must use the target's `test_ratio` and produce the target's number of training and test rows; otherwise `preprocess` raises a `ValueError`.
4. Set the seed with `Utility.set_seed()` and the hyperparameters with `Utility.set_hyperparameters()`.
5. Add the variable networks in order. Only the first is given `y_train`; each later one learns what the networks before it left unexplained. Then add the error network, then the final network, and build.
6. Predict with exactly one test array per variable network, in the order the networks were added, and with `test_target=y_test`. The error network takes its inputs from past residuals, so prediction needs the observed target: it evaluates the model on observed data rather than forecasting a period blind. The last value returned is the forecast for the step after the last observation.

### Supported forms

- **The target's own history only**: `example.py`.
- **The target and other inputs in a fixed order**: `example2.py` (Apple and the Nasdaq-100 index, bundled in `pecnet/example_datasets`) and `example3.py`.
- **Inputs in the order a `FeatureSelector` chooses them**: `example4.py`. The test arrays are passed in the order of `selector.selected_indices`.
- **External inputs only**: preprocess the target for its labels, discard its feature rows, and give `y_train` to the first input's network.

  ```python
  DataPreprocessor().reset()
  _, _, y_train, y_test = DataPreprocessor().preprocess(data=target, profile="target", fit=True, ...)
  X_train, X_test, _, _ = DataPreprocessor().preprocess(data=signal, profile="input", fit=True, ...)
  pecnet = (PecnetBuilder().add_variable_network(X_train, y_train)
                           .add_error_network()
                           .add_final_network()
                           .build())
  preds = pecnet.predict(X_test, test_target=y_test)
  ```

- **A later period with the trained model**: preprocess the new data under the same profiles with `fit=False`, the target first. With `fit=False` a profile replays the settings and transforms it was fitted with; the new period may choose its own `test_ratio`, shared by all its series.

  ```python
  _, _, _, y_test2 = DataPreprocessor().preprocess(data=target2, profile="target", fit=False, test_ratio=0.8)
  _, X_test2, _, _ = DataPreprocessor().preprocess(data=signal2, profile="input", fit=False, test_ratio=0.8)
  preds2 = pecnet.predict(X_test2, test_target=y_test2)
  ```

`example3.py` and `example4.py` are templates for data that is not distributed: place `5G_ProcessedData.csv` in `pecnet/example_datasets` to run them.

### Settings and restrictions

- `target_normalization_type` is `"window_mean"` (the default), `"ema"` or `None`. `None` keeps the target's level in the labels, which may suit a trending series poorly.
- `sampling_periods` are whole numbers of steps; with `conjoincy=False` a half period such as `22.5` is also supported, with blocks of 23 and 22 values in turn.
- `stride` is for an input sampled more finely than the target, with `conjoincy=False`, so that it gives one row per target row: for example a one-minute series with `stride=1440` beside a daily target.
- Series are matched row for row, by position, not by timestamp. They must be complete, finite and not constant; data with several columns should drop incomplete rows once across all the columns used, as `example3.py` and `example4.py` do.
- The test part needs at least `error_sequence_size + 2` rows, and the wavelet must be able to decompose a band of `sequence_size` values.
