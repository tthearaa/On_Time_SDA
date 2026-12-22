"""Statistics project: all 8 required items on delivered Olist orders. Writes out/stats.json. Seeded, so re-runs match."""
import pandas as pd, numpy as np, json, pathlib, warnings
from scipy import stats as st
import statsmodels.api as sm, statsmodels.formula.api as smf
from statsmodels.stats.proportion import proportions_ztest, confint_proportions_2indep, proportion_confint
from statsmodels.stats.oneway import anova_oneway
from statsmodels.stats.multicomp import pairwise_tukeyhsd
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.seasonal import STL
warnings.filterwarnings('ignore')
ROOT = pathlib.Path(__file__).resolve().parents[1]; R = {}; SEED = 42
d = pd.read_parquet(ROOT/'staging/delivered.parquet'); d['log_days'] = np.log(d.delivery_days); n = len(d)
# 1 descriptive
num = ['delivery_days','delay_days','price','freight_value','distance_km','review_score']
R['desc'] = {c: dict(n=int(d[c].count()), mean=d[c].mean(), median=d[c].median(), sd=d[c].std(), q1=d[c].quantile(.25), q3=d[c].quantile(.75), max=d[c].max(), skew=d[c].skew()) for c in num}
R['n'] = n; R['late_n'] = int(d.is_late.sum()); R['late_rate'] = d.is_late.mean(); R['late_rate_timestamp_def'] = d.late_by_timestamp.mean()
R['late_ci'] = proportion_confint(R['late_n'], n, method='wilson')
g = d.groupby('customer_region'); R['region'] = {k: dict(n=len(x), mean=x.delivery_days.mean(), median=x.delivery_days.median(), sd=x.delivery_days.std(), late=x.is_late.mean(), late_n=int(x.is_late.sum()), promised=x.estimated_days.median(), dist=x.distance_km.median()) for k,x in g}
R['payment'] = d.payment_type.value_counts(normalize=True).to_dict()
R['state'] = {k: dict(n=len(x), late=x.is_late.mean(), median=x.delivery_days.median()) for k,x in d.groupby('customer_state')}
# 2 EDA
c = np.clip(d.delivery_days, 0, 60); h,e = np.histogram(c, bins=np.arange(0,62,2)); R['hist'] = dict(counts=h.tolist(), edges=e.tolist())
R['over60'] = int((d.delivery_days>60).sum())
cols = ['delivery_days','delay_days','is_late','distance_km','freight_value','price','weight_g','review_score']
R['spearman'] = dict(cols=cols, m=d[cols].corr('spearman').round(3).values.tolist())
R['box'] = {k: x.delivery_days.quantile([.05,.25,.5,.75,.95]).tolist() for k,x in g}
# 3 distribution
s5 = d.sample(5000, random_state=SEED)
R['shapiro_raw'] = list(st.shapiro(s5.delivery_days)); R['shapiro_log'] = list(st.shapiro(s5.log_days))
mu, sd = d.log_days.mean(), d.log_days.std(); R['lognorm'] = dict(mu=mu, sd=sd)
R['p_gt30'] = dict(lognormal=1-st.norm.cdf((np.log(30)-mu)/sd), normal=1-st.norm.cdf((30-d.delivery_days.mean())/d.delivery_days.std()), actual=(d.delivery_days>30).mean())
p = R['late_rate']; R['binom'] = dict(n=20, p_any=1-st.binom.pmf(0,20,p), p_3plus=1-st.binom.cdf(2,20,p), expected=20*p)
q = np.linspace(.005,.995,60); R['qq'] = dict(theory=st.norm.ppf(q).round(4).tolist(), raw=((d.delivery_days.quantile(q)-d.delivery_days.mean())/d.delivery_days.std()).round(4).tolist(), log=((d.log_days.quantile(q)-mu)/sd).round(4).tolist())
# 4 hypothesis tests
r = d.dropna(subset=['review_score']); a, b = r[r.is_late==1].review_score, r[r.is_late==0].review_score
U, pU = st.mannwhitneyu(a, b); w = st.ttest_ind(a, b, equal_var=False); ci = w.confidence_interval()
R['t_review'] = dict(n_late=len(a), n_on=len(b), mean_late=a.mean(), mean_on=b.mean(), med_late=a.median(), med_on=b.median(), U=U, pU=pU, rank_biserial=2*U/(len(a)*len(b))-1, welch_t=w.statistic, welch_p=w.pvalue, df=w.df, ci=[ci.low,ci.high])
R['review_dist'] = {k: r[r.is_late==v].review_score.value_counts(normalize=True).sort_index().tolist() for k,v in [('late',1),('on',0)]}
x1, x0 = d[~d.same_state].is_late, d[d.same_state].is_late
z, pz = proportions_ztest([x1.sum(), x0.sum()], [len(x1), len(x0)]); lo, hi = confint_proportions_2indep(x1.sum(), len(x1), x0.sum(), len(x0), method='wald')
R['t_state'] = dict(n_diff=len(x1), n_same=len(x0), late_diff=x1.mean(), late_same=x0.mean(), z=z, p=pz, ci=[lo,hi], med_diff=d[~d.same_state].delivery_days.median(), med_same=d[d.same_state].delivery_days.median())
# 5 ANOVA on log days
groups = [x.log_days.values for _,x in g]; names = [k for k,_ in g]
F, pF = st.f_oneway(*groups); lev = st.levene(*groups); wa = anova_oneway(groups, use_var='unequal')
gm = d.log_days.mean(); ssb = sum(len(x)*(x.mean()-gm)**2 for x in groups); eta = ssb/((d.log_days-gm)**2).sum()
tk = pairwise_tukeyhsd(d.log_days, d.customer_region)
R['anova'] = dict(F=F, p=pF, df=[len(groups)-1, n-len(groups)], levene=[lev.statistic, lev.pvalue], welch_F=wa.statistic, welch_p=wa.pvalue, welch_df=list(wa.df), eta2=eta, sd_by_group={k: float(np.std(x,ddof=1)) for k,x in zip(names,groups)},
   geo_mean={k: float(np.exp(x.mean())) for k,x in zip(names,groups)}, kruskal=list(st.kruskal(*groups)),
   tukey=[dict(a=r[0],b=r[1],ratio=float(np.exp(r[2])),p=float(r[3]),lo=float(np.exp(r[4])),hi=float(np.exp(r[5])),reject=bool(r[6])) for r in tk.summary().data[1:]])
# Games-Howell (no equal-variance assumption)
gh=[]; k=len(groups)
for i in range(k):
    for j in range(i+1,k):
        A,B=groups[i],groups[j]; va,vb=A.var(ddof=1)/len(A),B.var(ddof=1)/len(B); t=abs(A.mean()-B.mean())/np.sqrt(va+vb); df=(va+vb)**2/(va**2/(len(A)-1)+vb**2/(len(B)-1))
        gh.append(dict(a=names[i],b=names[j],p=float(st.studentized_range.sf(t*np.sqrt(2),k,df))))
R['games_howell']=gh
# 6 chi-square region x late
ct = pd.crosstab(d.customer_region, d.is_late.astype(int)); chi, pc, dof, ex = st.chi2_contingency(ct)
res = (ct-ex)/np.sqrt(ex*(1-ct.sum(1).values[:,None]/n)*(1-ct.sum(0).values/n))
R['chi'] = dict(table=ct.values.tolist(), rows=ct.index.tolist(), expected=ex.round(1).tolist(), min_expected=ex.min(), chi2=chi, p=pc, dof=dof, V=np.sqrt(chi/n/(min(ct.shape)-1)), adj_resid=res.iloc[:,1].round(2).to_dict())
# 7 correlation + regression
m = d.dropna(subset=['distance_km']).copy(); m['dist100']=m.distance_km/100; m['same']=m.same_state.astype(int); m['log_freight']=np.log1p(m.freight_value); m['log_weight']=np.log1p(m.weight_g); m['log_price']=np.log(m.price)
R['r_dist'] = list(st.spearmanr(m.distance_km, m.delivery_days)); R['pearson_dist_log']=list(st.pearsonr(m.distance_km,m.log_days))
f = 'log_days ~ dist100 + same + log_freight + log_weight + log_price'
o = smf.ols(f, m).fit(cov_type='HC3'); X = o.model.exog
R['ols'] = dict(n=int(o.nobs), r2=o.rsquared, adj=o.rsquared_adj, F=o.fvalue, coef={k: dict(b=o.params[k], pct=100*(np.exp(o.params[k])-1), lo=100*(np.exp(o.conf_int().loc[k,0])-1), hi=100*(np.exp(o.conf_int().loc[k,1])-1), p=o.pvalues[k]) for k in o.params.index}, vif={k: variance_inflation_factor(X,i) for i,k in enumerate(o.params.index) if i}, resid_skew=float(st.skew(o.resid)))
sc = m.sample(700, random_state=SEED); R['scatter'] = dict(x=sc.distance_km.round(0).tolist(), y=sc.delivery_days.round(1).tolist())
R['dist_bins'] = [dict(lo=float(i.left),n=len(x),med=x.delivery_days.median(),late=x.is_late.mean()) for i,x in m.groupby(pd.cut(m.distance_km,[-1,100,250,500,750,1000,1500,2000,3500]))]
# 8 time series: orders per day (all orders), 2017-01-01 .. 2018-08-15
o_all = pd.read_parquet(ROOT/'staging/orders.parquet'); y = o_all.set_index('order_purchase_timestamp').resample('D').size().loc['2017-01-05':'2018-08-15'].astype(float)
stl = STL(y, period=7, robust=True).fit(); H = 28; tr, te = y[:-H], y[-H:]
hw = ExponentialSmoothing(tr, trend='add', damped_trend=True, seasonal='add', seasonal_periods=7).fit(); fc = hw.forecast(H)
naive = pd.Series(np.tile(tr[-7:].values, H//7), te.index); avg = pd.Series(tr[-28:].mean(), te.index)
er = lambda f: dict(mae=float((te-f).abs().mean()), mape=float(((te-f).abs()/te).mean()*100), rmse=float(np.sqrt(((te-f)**2).mean())))
dow = y.groupby(y.index.dayofweek).mean(); ls = STL(np.log(y), period=7, robust=True).fit()
R['ts'] = dict(start=str(y.index[0].date()), end=str(y.index[-1].date()), days=len(y), hw=er(fc), naive=er(naive), avg=er(avg), test=dict(dates=[str(i.date()) for i in te.index], actual=te.tolist(), fc=fc.round(1).tolist()),
   tail=dict(dates=[str(i.date()) for i in y[-84:].index], y=y[-84:].tolist()), weekly=dict(dates=[str(i.date()) for i in y.resample('W').sum()[1:-1].index], y=y.resample('W').sum()[1:-1].tolist()), dow=dow.round(1).tolist(), peak=[str(y.idxmax().date()), y.max()], strength_season=float(max(0,1-ls.resid.var()/(ls.resid+ls.seasonal).var())), strength_trend=float(max(0,1-ls.resid.var()/(ls.resid+ls.trend).var())), trend_weekly=stl.trend[::7].round(1).tolist())
mo = d.assign(m=d.order_purchase_timestamp.dt.strftime('%Y-%m')).groupby('m').agg(n=('is_late','size'), late=('is_late','mean'), med=('delivery_days','median')).loc['2017-01':'2018-08']
R['monthly'] = mo.reset_index().to_dict('list')
json.dump(R, open(ROOT/'out/stats.json','w'), indent=1, default=float)
