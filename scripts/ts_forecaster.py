# %%
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.stattools import adfuller
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.graphics.tsaplots import plot_predict

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# %%
data = pd.read_csv(PROJECT_ROOT / "data/processed/frame_detections.csv")

# %%
data

# %%
data_fnaf = data[['frame_index', 'has_three_persons']]
data_fnaf

# %%
data_fnaf = data_fnaf.rename(columns={'frame_index': 'ds', 'has_three_persons': 'ts'})

# %%
plt.figure()
plt.plot(data_fnaf.ts)

# %%
def log_transform(df, ts): return df[ts].apply(lambda x: np.log(x))

# %%
data_fnaf['ts_log'] = log_transform(data_fnaf, 'ts')

# %%
decomposition = seasonal_decompose(data_fnaf['ts'], period =48, extrapolate_trend=1)

# %%
New_DF = data_fnaf.copy()
New_DF.loc[:,'trend']=decomposition.trend
New_DF.loc[:,'seasonal']=decomposition.seasonal
New_DF.loc[:,'residuals']=decomposition.resid

# %%
def plot_decomposition(df, ts, trend,seasonal, residual):
  f, ((ax1,ax2),(ax3,ax4)) = plt.subplots(2,2, figsize=(15,8), sharex=True )

  ax1.plot(df[ts], label="Original")
  ax1.legend(loc='best')
  ax1.tick_params(axis ='x', rotation=45)

  ax2.plot(df[trend], label="Trend")
  ax2.legend(loc='best')
  ax2.tick_params(axis ='x', rotation=45)

  ax3.plot(df[seasonal], label="Seasonal")
  ax3.legend(loc='best')
  ax3.tick_params(axis ='x', rotation=45)

  ax4.plot(df[residual], label="Residuals")
  ax4.legend(loc='best')
  ax4.tick_params(axis ='x', rotation=45)

  plt.tight_layout()
  plt.show()

# %%
plot_decomposition(New_DF, ts='ts', trend='trend', seasonal='seasonal', residual='residuals')

# %%
dftest = adfuller(New_DF['residuals'], autolag='AIC')

# %%
def test_stationarity(df, ts):

  rolmean = df[ts].rolling(window=12, center= False).mean()
  rolstd =  df[ts].rolling(window=12, center = False).std()

  orig = plt.plot(df[ts], color = 'blue', label ="Original")
  mean = plt.plot(rolmean, color ='red', label ="Rolling Mean")
  std = plt.plot(rolstd, color='black', label ="Rolling Std")
  plt.legend(loc = 'best')
  plt.title("Rolling Mean and Standard Deviation for  %s" %(ts))
  plt.xticks(rotation =45)
  plt.show(block = False)
  plt.close

  print('Results:')
  dftest = adfuller(df[ts], autolag='AIC')
  dfoutput = pd.Series(dftest[0:4], index=["Test Statistic",'p=value','# Lasgs Used',' Number of Observations'])

  for key, value in dftest[4].items():
    dfoutput['Critical Value(%s)' %key]= value

  print(dfoutput)

# %%
test_stationarity(df=New_DF, ts='residuals')

# %% [markdown]
# ### Autocorrelation and Partial Autocorrelation Plots

# %%
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf

# Create figure
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12,8))

# Plot the ACF of df
plot_acf(New_DF['residuals'], lags=10, zero=False, ax=ax1);

# Plot the PACF of df
plot_pacf(New_DF['residuals'], lags=10, zero=False, ax=ax2);

# %% [markdown]
# ## Forecasting Using ARIMA

# %%
def run_Arima(df,ts,p,d,q):
  model =ARIMA(df[ts], order=(p,d,q))
  results_arima=model.fit()

  len_results =len(results_arima.fittedvalues)
  ts_modified =df[ts][-len_results:]

  rss = sum((results_arima.fittedvalues-ts_modified)**2)
  rmse = np.sqrt(rss/len(df[ts]))
  print("RMSE: ",rmse)

  plt.figure()
  plt.plot(df[ts])
  plt.plot(results_arima.fittedvalues, color='red')
  plt.show()

  return results_arima

# %%
New_DF =New_DF.fillna(value=0)

# %%
Model_AR = run_Arima(df=New_DF, ts='residuals',p=16,d=1,q=1)

# %%
my_forecast = Model_AR.forecast(48)

# %%
plt.figure()
plt.plot(New_DF['residuals'])
plt.plot(my_forecast, color='green')

# %%
Model_AR.summary()

# %%
Model_AR.conf_int(alpha=0.05)

# %%
fig, ax = plt.subplots()
ax = New_DF['residuals'].plot(ax=ax)
plot_predict(Model_AR,390,450, ax=ax)
plt.show()

# %% [markdown]
# ### Forecast Trend

# %%
def predict_trend_poly(X_test, DF, trend, order, plot=True):
  y=DF[trend].to_numpy()
  N=len(y)
  X=np.linspace(0,len(y),len(y))
  coefficients=np.polyfit(X, y, deg=order)
  fit_line= np.poly1d(coefficients)
  X_predict=np.linspace(0,X_test+50,200)

  if plot:
      plt.figure()
      plt.scatter(X,y, s= 6)
      plt.plot(X_predict,fit_line(X_predict), color='red', alpha=0.5)

  return fit_line(X_test)

# %%
predict_trend_poly(430, New_DF, 'trend', order = 2)

# %%
def predict_seasonal(X_test, DF, seasonal, plot=True):
  dupes= New_DF['seasonal'].duplicated().to_numpy()
  master=New_DF['seasonal'][dupes==0].to_numpy()
  y_out=master
  max_extrapolate = X_test+50
  size_master=len(master)
  iters=max_extrapolate//size_master
  for i in range(iters):
    y_out = np.hstack((y_out, master))

  if plot:
    plt.figure()
    plt.plot(y_out)

  return (y_out[X_test])

# %%
predict_seasonal(12, New_DF, 'seasonal')

# %%
def predict_residuals(X_test,model, DF, residuals, plot=True):
  resid_hist=DF[residuals].to_numpy()
  extra_periods=X_test-len(resid_hist)
  future = extra_periods>0
  if future:
    extra=model.forecast(extra_periods+20).to_numpy()
    print('test')
    if plot:
      fig, ax = plt.subplots()
      ax = DF[residuals].plot(ax=ax)
      plot_predict(Model_AR,len(resid_hist),len(resid_hist)+extra_periods+19, ax=ax)
      plt.show()
    return extra[int(extra_periods)]

  else:
    return resid_hist[X_test]

# %%
def TimeSeries_Inf(X_test, model, DF,trend,seasonal, residuals, order):
  DF_=DF
  trend_val   = predict_trend_poly(X_test, DF_, trend, order)
  seasonal_val= predict_seasonal(X_test, DF_,seasonal)
  resid_val   = predict_residuals(X_test, model, DF_,residuals)

  return trend_val+seasonal_val+resid_val

# %%
TimeSeries_Inf(420, Model_AR, New_DF, 'trend', 'seasonal', 'residuals', 2)


