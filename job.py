import hashlib
import re
import time
import urllib.request

ARCHIVE_HOSTS = (
    "https://data.binance.vision/",
    "https://s3-ap-northeast-1.amazonaws.com/data.binance.vision/",
)

def smoke():
    key = "data/futures/um/monthly/klines/BTCUSDT/1m/BTCUSDT-1m-2024-08.zip"
    errors = []
    for base in ARCHIVE_HOSTS:
        start = time.monotonic()
        try:
            with urllib.request.urlopen(base + key + ".CHECKSUM", timeout=45) as response:
                checksum = response.read(2048).decode("ascii").split()[0].lower()
            if not re.fullmatch(r"[a-f0-9]{64}", checksum):
                raise ValueError("Invalid checksum response")
            digest = hashlib.sha256()
            size = 0
            with urllib.request.urlopen(base + key, timeout=60) as response:
                for block in iter(lambda: response.read(262144), b""):
                    digest.update(block)
                    size += len(block)
            if digest.hexdigest() != checksum or not size:
                raise ValueError("Checksum or size mismatch")
            print(f"SMOKE PASS endpoint={base} key={key} bytes={size} seconds={time.monotonic()-start:.3f} sha256={checksum}", flush=True)
            return
        except (OSError, ValueError, IndexError) as error:
            errors.append(f"{base} {error}")
    raise RuntimeError("GHA BLOCKED: " + " | ".join(errors))


if __name__ == '__main__':
    import sys
    if sys.argv[1:] == ['--smoke']:
        smoke()
        sys.exit(0)

import numpy as np
import pandas as pd
from scipy.stats import rankdata
import features as pilot_features

WINDOWS = (5, 15, 60, 240, 1440)
HORIZONS = (1, 5, 15, 30, 60, 240, 480, 1440)
SEAL_MS = 1763164800000
MINUTE_MS = 60000


def epoch_ms(index):
    return index.to_numpy(dtype="datetime64[ms]").view("int64")


def ratio(a, b):
    return a / b.where(b != 0)


def consecutive(series, n):
    return series.notna().rolling(n).sum().eq(n)


def settlement_index(funding):
    payments = funding.funding_rate.dropna().sort_index()
    ticks = epoch_ms(payments.index)
    if not len(ticks):
        return ticks, np.array([0.]), ticks, ticks
    amounts = payments.to_numpy(dtype="float64")
    cadence = funding.funding_interval_hours.reindex(payments.index).to_numpy(float)*3600000
    if (not np.isfinite(amounts).all() or not np.isfinite(cadence).all()
            or np.any(cadence<=0) or np.any(cadence%MINUTE_MS!=0)):
        raise ValueError("invalid settlement rate or reported interval")
    cadence = cadence.astype("int64")
    nominal = (ticks+MINUTE_MS//2)//MINUTE_MS*MINUTE_MS
    uncertain = []
    for i in range(1,len(ticks)):
        step = cadence[i]
        distance = nominal[i]-nominal[i-1]
        if distance==step:
            continue
        if distance==0:
            # Two observations in a single nominal slot do not establish two payments.
            uncertain.append((ticks[i-1],ticks[i]))
        elif cadence[i-1]==step and distance%step==0:
            # The missing rate is unknown, as is its exact event millisecond.
            # Preserve the full interval whose nearest minute is this schedule slot.
            for slot in range(nominal[i-1]+step,nominal[i],step):
                uncertain.append((slot-MINUTE_MS//2,slot+MINUTE_MS//2-1))
        else:
            # Endpoints cannot identify the intermediate cadence or its event times.
            if ticks[i]-ticks[i-1]>1:
                uncertain.append((ticks[i-1]+1,ticks[i]-1))
    merged=[]
    for start,end in sorted(uncertain):
        if merged and start<=merged[-1][1]+1:
            merged[-1]=(merged[-1][0],max(merged[-1][1],end))
        else:
            merged.append((start,end))
    left = np.array([x for x,_ in merged],dtype=np.int64)
    right = np.array([y for _,y in merged],dtype=np.int64)
    return ticks,np.r_[0.,np.cumsum(amounts)],left,right


def funding_window_sums(entry_ms, exit_ms, funding, prepared=None):
    """Observed signed cost in (entry,exit]; unknown interior events mask their candidates."""
    ticks,cumulative,left,right = settlement_index(funding) if prepared is None else prepared
    entry_ms=np.asarray(entry_ms,dtype=np.int64)
    exit_ms=np.asarray(exit_ms,dtype=np.int64)
    if not len(ticks):
        return np.full(len(entry_ms),np.nan), np.ones(len(entry_ms),dtype=bool)
    first = np.searchsorted(ticks,entry_ms,side="right")
    last = np.searchsorted(ticks,exit_ms,side="right")
    past = exit_ms>ticks[-1]
    known=(entry_ms>=ticks[0]) & ~past
    known &= (np.searchsorted(left,exit_ms,side="right")
              ==np.searchsorted(right,entry_ms,side="right"))
    return np.where(known,10000*(cumulative[last]-cumulative[first]),np.nan),past


def atlas_targets(bars, funding):
    """Positive funding is a long's payment. Exit is the exclusive bar boundary."""
    times = epoch_ms(bars.index)
    entry = bars.open.shift(-1)
    entry_ms = times + MINUTE_MS
    complete = bars[["open", "high", "low", "close"]].notna().all(axis=1)
    output, outside = {}, {}
    prepared = settlement_index(funding)
    for h in HORIZONS:
        exit_ms = entry_ms + h * MINUTE_MS
        valid = (complete.rolling(h).sum().shift(-h).eq(h)
                 & complete & (exit_ms < SEAL_MS))
        exit_close = bars.close.shift(-h)
        high = bars.high.rolling(h).max().shift(-h)
        low = bars.low.rolling(h).min().shift(-h)
        for label, series in (("ret", exit_close), ("mfe", high), ("mae", low)):
            output[f"fwd_{label}_{h}_bp"] = (10000 * np.log(ratio(series, entry))).where(valid)
        amount,past = funding_window_sums(entry_ms,exit_ms,funding,prepared)
        output[f"fwd_funding_{h}_bp"] = pd.Series(amount,index=bars.index).where(valid)
        outside[h] = valid & past
    return pd.DataFrame(output), outside


def period_features(bars, prefix, listing_ms=None):
    idx = bars.index
    clock = idx.tz_convert("UTC").tz_localize(None)
    close = bars.close
    for name, freq in (("week", "W-SUN"), ("month", "M")):
        period = clock.to_period(freq)
        starts = period.start_time.tz_localize("UTC")
        first = bars.open.groupby(period).transform("first")
        # A window starting midway through a period cannot establish its open.
        intended_start = np.maximum(epoch_ms(starts), listing_ms) if listing_ms is not None else epoch_ms(starts)
        ordinal = bars.groupby(period).cumcount().to_numpy()
        from_open = epoch_ms(idx) - ordinal * MINUTE_MS == intended_start
        clean = bars[["open", "high", "low", "close"]].notna().all(axis=1)
        whole = clean.groupby(period).cummin() & from_open
        hi = bars.high.groupby(period).cummax().where(whole)
        lo = bars.low.groupby(period).cummin().where(whole)
        op = first.where(whole)
        levels = pd.DataFrame(dict(open=op, high=hi, low=lo, close=close.where(whole)))
        prev = levels.loc[~period.duplicated(keep="last")].copy()
        prev.index = period[~period.duplicated(keep="last")] + 1
        prev = prev.reindex(period)
        prev.index = idx
        for scope, o, h, l in (("current", op, hi, lo), ("previous", prev.open, prev.high, prev.low)):
            for kind, v in (("open", o), ("high", h), ("low", l)):
                yield f"{prefix}{name}_{scope}_{kind}_distance_bp", 10000*(ratio(close, v)-1)
                yield f"{prefix}{name}_{scope}_{kind}_relative_previous_close", ratio(v,prev.close)
            position=ratio(close-l, h-l)
            yield f"{prefix}{name}_{scope}_position", position.clip(0,1)
            if scope=="previous":
                yield f"{prefix}{name}_{scope}_position_unbounded",position
        yield f"{prefix}{name}_ret_so_far_bp", 10000*np.log(ratio(close, op))
        yield f"{prefix}{name}_previous_ret_bp", 10000*np.log(ratio(prev.close, prev.open))


def aligned_snapshot(series, index, delay, valid_for):
    available = series.copy()
    available.index = available.index + pd.Timedelta(minutes=delay)
    close = index + pd.Timedelta(minutes=1)
    result = available.reindex(close, method="ffill",
                               tolerance=pd.Timedelta(minutes=valid_for)-pd.Timedelta(nanoseconds=1))
    result.index = index
    return result


def numeric_features(b, btc, eth, mark, index_price, premium, metrics, funding, listing_ms):
    c, high, low, vol, quote = b.close, b.high, b.low, b.volume, b.quote_volume
    buy = b.taker_buy_base_volume
    pilot = b.assign(notional=quote, buy_volume=buy)
    ret = np.log(c).diff()
    idx = b.index
    clock = idx.minute
    yield "hour_of_day", pd.Series(idx.hour, index=idx)
    yield "day_of_week", pd.Series(idx.dayofweek, index=idx)
    yield "minute_of_hour", pd.Series(clock, index=idx)
    yield "quarter_hour_boundary", pd.Series((clock%15 == 0).astype(float), index=idx)
    share = ratio(buy, vol)
    boundary = share.reindex(idx.floor("15min"))
    boundary.index = idx
    yield "boundary_minute_taker_buy_share", boundary
    yield "listing_age_days", pd.Series((epoch_ms(idx)+MINUTE_MS-listing_ms)/86400000, index=idx)
    yield from period_features(b, "", listing_ms)
    yield from period_features(btc, "btc_")
    yield "mark_index_basis_bp", 10000*(ratio(mark.close, index_price.close)-1)
    yield "premium_index_level", premium.close
    fund = funding.funding_rate.dropna().sort_index()
    closes = idx + pd.Timedelta(minutes=1)
    fund_grid = fund.reindex(closes, method="ffill")
    latest = pd.Series(epoch_ms(fund.index), index=fund.index).reindex(closes, method="ffill")
    interval = funding.funding_interval_hours.reindex(fund.index).reindex(closes, method="ffill")
    fund_grid = fund_grid.where(epoch_ms(closes)-latest < interval * 3600000)
    fund_grid.index = idx
    yield "funding_level_bp", fund_grid*10000
    signed = 2*b.taker_buy_quote_volume-quote
    spread = high-low
    body = (c-b.open).abs()
    yield "candle_body_fraction", ratio(body, spread)
    yield "candle_upper_wick_fraction", ratio(high-np.maximum(c, b.open), spread)
    yield "candle_lower_wick_fraction", ratio(np.minimum(c, b.open)-low, spread)
    for inclusive in (False, True):
        previous_open, previous_close = b.open.shift(), c.shift()
        covered = ((np.maximum(b.open,c)>=np.maximum(previous_open,previous_close))
                   & (np.minimum(b.open,c)<=np.minimum(previous_open,previous_close))) if inclusive else (
                   (np.maximum(b.open,c)>np.maximum(previous_open,previous_close))
                   & (np.minimum(b.open,c)<np.minimum(previous_open,previous_close)))
        inside = ((high<=high.shift())&(low>=low.shift()) if inclusive else
                  (high<high.shift())&(low>low.shift()))
        name = "inclusive" if inclusive else "strict"
        yield f"engulf_{name}", (np.sign(c-b.open)*covered*((c-b.open)*(previous_close-previous_open)<0)).where(c.notna()&previous_close.notna())
        yield f"inside_bar_{name}", inside.astype(float).where(c.notna()&previous_close.notna())
    # Restart recursions at every missing OHLCV bar.
    valid = pilot[["close","high","low","volume","notional","buy_volume"]].notna().all(axis=1)
    runs = [series.index for _,series in pilot[valid].groupby((~valid).cumsum()[valid])]
    for family, windows in (("ema",(10,20,25,40,50,100,200,400)), ("atr",(7,14,28)),
                            ("rsi",(7,14,28)), ("vwap",WINDOWS), ("realized_volatility",WINDOWS),
                            ("taker_buy_share",WINDOWS), ("turnover_burst_ratio",WINDOWS)):
        for w in windows:
            if family in {"ema","atr","rsi"}:
                out = pd.Series(np.nan, index=idx)
                for run in runs:
                    section = pilot.loc[run]
                    out.loc[run] = pilot_features.REGISTRY[family].function(section,w)
            else:
                out = pilot_features.REGISTRY[family].function(pilot,w)
            if family in {"ema","vwap"}:
                out = 10000*(ratio(c,out)-1)
            if family=="atr":
                out = 10000*ratio(out,c)
            yield f"{family}_{w}", out
    for w in (10,20,25,40,50,100,200,400):
        yield f"sma_distance_bp_{w}", 10000*(ratio(c,c.rolling(w).mean())-1)
    for w in (5,10,20):
        yield f"roc_{w}", (100*(ratio(c,c.shift(w))-1)).where(consecutive(c,w+1))
    for w in (10,20,40):
        hi, lo = high.rolling(w).max(), low.rolling(w).min()
        yield f"donchian_position_{w}", ratio(c-lo,hi-lo)
        yield f"donchian_width_bp_{w}", 10000*ratio(hi-lo,c)
        mean = c.rolling(w).mean()
        std = c.rolling(w).std(ddof=0)
        yield f"bollinger_z_{w}", ratio(c-mean,std)
        for k in (1,2,4):
            yield f"bollinger_bandwidth_{w}_{k}", ratio(2*k*std,mean)
    for w in (7,14,28):
        hh, ll = high.rolling(w).max(), low.rolling(w).min()
        k = 100*ratio(c-ll,hh-ll)
        yield f"williams_r_{w}", k-100
        for smooth in (1,2,3,6):
            sk = k.rolling(smooth).mean()
            yield f"stoch_k_{w}_{smooth}", sk
            for d in (1,2,3,6):
                yield f"stoch_d_{w}_{smooth}_{d}", sk.rolling(d).mean()
        typical = (high+low+c)/3
        flow = typical*vol
        direction = np.sign(typical.diff())
        pos = flow.where(direction>0,0).where(direction.notna()).rolling(w).sum()
        neg = flow.where(direction<0,0).where(direction.notna()).rolling(w).sum()
        yield f"mfi_{w}", 100*ratio(pos,pos+neg)
    for w in (10,11,21,42):
        mf = ratio(2*c-high-low,high-low)*vol
        yield f"cmf_{w}", ratio(mf.rolling(w).sum(),vol.rolling(w).sum())
    btc_ret = np.log(btc.close).diff()
    for w in WINDOWS:
        rv = pilot_features.realized_volatility(pilot,w)
        yield f"vol_of_vol_{w}", rv.rolling(w).std()
        yield f"vol_percentile_{w}", (rv.rolling(w+1).rank(method="average")-1)/w
        yield f"amihud_{w}", ratio(ret.abs(),quote).rolling(w).mean()
        yield f"turnover_rank_{w}", quote.rolling(w).rank(pct=True)
        yield f"turnover_median_ratio_{w}", ratio(vol,vol.shift().rolling(w).median())
        yield f"funding_change_{w}_bp", 10000*fund_grid.diff(w).where(consecutive(fund_grid,w+1))
        pr = premium.close
        yield f"premium_slope_{w}", pr.diff(w).where(consecutive(pr,w+1))/w
        yield f"premium_z_{w}", ratio(pr-pr.rolling(w).mean(),pr.rolling(w).std(ddof=0))
        yield f"efficiency_ratio_{w}", ratio(c.diff(w).abs(), c.diff().abs().rolling(w).sum())
        dispersion=ret.rolling(w).var()
        adjusted_skew=ret.rolling(w).skew().where(dispersion>0)
        adjusted_excess=ret.rolling(w).kurt().where(dispersion>0)
        raw_excess=((adjusted_excess*(w-2)*(w-3)/(w-1))-6)/(w+1)
        yield f"return_skew_{w}", adjusted_skew
        yield f"return_raw_skew_{w}", adjusted_skew*(w-2)/np.sqrt(w*(w-1))
        yield f"return_excess_kurtosis_{w}", adjusted_excess
        yield f"return_raw_excess_kurtosis_{w}", raw_excess
        yield f"return_pearson_kurtosis_{w}", raw_excess+3
        yield f"signed_turnover_fraction_{w}", ratio(signed.rolling(w).sum(),quote.rolling(w).sum())
        yield f"absorption_imbalance_{w}", ratio(signed.rolling(w).sum().abs(),quote.rolling(w).sum())
        yield f"absorption_impact_{w}", ratio(ret.rolling(w).sum().abs(),quote.rolling(w).sum())
        yield f"taker_buy_quote_share_{w}", ratio(b.taker_buy_quote_volume.rolling(w).sum(),quote.rolling(w).sum())
        yield f"obv_change_{w}", (np.sign(c.diff())*vol).rolling(w).sum()
        yield f"btc_beta_{w}", ratio(ret.rolling(w).cov(btc_ret),btc_ret.rolling(w).var())
        for ref_name, ref in (("btc",btc), ("eth",eth)):
            other = np.log(ref.close).diff().rolling(w).sum()
            yield f"relative_ret_{ref_name}_{w}_bp", 10000*(ret.rolling(w).sum()-other)
            yield f"relative_turnover_{ref_name}_{w}", ratio(quote.rolling(w).sum(),ref.quote_volume.rolling(w).sum())
        for lag in range(1,6):
            yield f"btc_lead_{lag}_corr_{w}", ret.rolling(w).corr(btc_ret.shift(lag))
    for delay in (0,5):
        suffix = f"m{delay}"
        columns = {}
        for label, key in (("oi","sum_open_interest"),("oi_value","sum_open_interest_value"),
                           ("top_account_ratio","count_toptrader_long_short_ratio"),
                           ("top_position_ratio","sum_toptrader_long_short_ratio"),
                           ("global_ratio","count_long_short_ratio"),("taker_volume_ratio","sum_taker_long_short_vol_ratio")):
            columns[label] = aligned_snapshot(metrics[key],idx,delay,5)
            yield f"{label}_{suffix}", columns[label]
        oi = columns["oi"]
        yield f"oi_value_times_funding_{suffix}", fund_grid*columns["oi_value"]
        for top in ("top_account_ratio","top_position_ratio"):
            top_frac = ratio(columns[top],1+columns[top]).where(columns[top]>=0)
            global_frac = ratio(columns["global_ratio"],1+columns["global_ratio"]).where(columns["global_ratio"]>=0)
            yield f"{top}_long_fraction_{suffix}", top_frac
            yield f"{top}_minus_global_long_fraction_{suffix}",top_frac-global_frac
            contrast = ratio(columns[top],columns["global_ratio"])-1
            yield f"{top}_vs_global_{suffix}", contrast
            for w in WINDOWS:
                yield f"{top}_vs_global_change_{w}_{suffix}", contrast.diff(w).where(consecutive(contrast,w+1))
        for w in WINDOWS:
            d = np.log(oi.where(oi>0)).diff(w).where(consecutive(oi,w+1))
            yield f"oi_change_{w}_{suffix}", d
            yield f"oi_absolute_change_{w}_{suffix}",oi.diff(w).where(consecutive(oi,w+1))
            r=ret.rolling(w).sum()
            yield f"oi_price_divergence_{w}_{suffix}", d-r
            yield f"oi_price_quadrant_{w}_{suffix}",(3*np.sign(r)+np.sign(d)).where(d.notna()&r.notna())
            for label in ("top_account_ratio","top_position_ratio","global_ratio","taker_volume_ratio"):
                xs=columns[label]
                yield f"{label}_change_{w}_{suffix}",xs.diff(w).where(consecutive(xs,w+1))
            yield f"oi_weighted_funding_{w}_{suffix}", ratio((fund_grid*columns["oi_value"]).rolling(w).sum(),
                                                               columns["oi_value"].rolling(w).sum())



from itertools import combinations
from scipy.signal import lfilter


def wma(s, n):
    # sum(i*x_i) on equally spaced observations; shift the origin to the window.
    i = pd.Series(np.arange(len(s),dtype="float64"),index=s.index)
    return ((s*i).rolling(n).sum()-(i-n)*s.rolling(n).sum())/(n*(n+1)/2)


def _adx_seed(series,n):
    out = series.copy()
    if len(out)<=n:
        return out*np.nan
    out.iloc[n] = (series.iloc[1:n].sum()*(1-1/n)+series.iloc[n])/n
    out.iloc[:n] = np.nan
    return out.ewm(alpha=1/n,adjust=False).mean()


def adx_family(b,n):
    up,down=b.high.diff(), -b.low.diff()
    plus=up.where((up>down)&(up>0),0.)
    minus=down.where((down>up)&(down>0),0.)
    prev=b.close.shift()
    tr=pd.concat((b.high-b.low,(b.high-prev).abs(),(b.low-prev).abs()),axis=1).max(axis=1)
    atr=_adx_seed(tr,n)
    di_p=(100*ratio(_adx_seed(plus,n),atr)).where(atr!=0,0.)
    di_n=(100*ratio(_adx_seed(minus,n),atr)).where(atr!=0,0.)
    dx=(100*ratio((di_p-di_n).abs(),di_p+di_n)).where(di_p+di_n!=0,0.)
    return pd.DataFrame(dict(plus_di=di_p,minus_di=di_n,adx=pilot_features._smoothed(dx,n,1/n)))


def without_gaps(b, fn):
    ok = b[["open","high","low","close"]].notna().all(axis=1)
    if ok.all():
        return fn(b)
    pieces=[fn(part) for _,part in b.loc[ok].groupby((~ok).cumsum()[ok])]
    return pd.concat(pieces).reindex(b.index) if pieces else fn(b.iloc[:0]).reindex(b.index)


def additional_families(b,btc,eth):
    c,h,l,o,q,v=b.close,b.high,b.low,b.open,b.quote_volume,b.volume
    bp=lambda z: 10000*(ratio(c,z)-1)
    typical=(h+l+c)/3
    ret=np.log(c).diff()
    yield "synthetic_ethbtc_usdm",ratio(eth.close,btc.close)
    for n in (7,14,28):
        result=without_gaps(b,lambda part:adx_family(part,n))
        for name in result:
            yield f"{name}_{n}",result[name]
    for n in (10,20,40):
        # CCI uses mean absolute distance to the current window mean.
        arr = typical.to_numpy()
        mad = np.full(len(arr),np.nan)
        if len(arr)>=n:
            view=np.lib.stride_tricks.sliding_window_view(arr,n)
            for i in range(0,len(view),4096):
                block=view[i:i+4096]
                mad[n-1+i:n-1+i+len(block)]=np.abs(block-block.mean(axis=1)[:,None]).mean(axis=1)
        yield f"cci_{n}",ratio(typical-typical.rolling(n).mean(),pd.Series(.015*mad,index=c.index))
        yield f"hma_distance_bp_{n}",bp(wma(2*wma(c,n//2)-wma(c,n),int(np.sqrt(n))))
    for n in (5,10,20):
        mid=typical.rolling(n).mean()
        width=(h-l).rolling(n).mean()
        yield f"keltner_original_position_{n}",ratio(c-mid,width)
    for fast,slow,signal in ((6,13,4),(6,13,5),(12,26,9),(24,52,18)):
        def macd(part):
            m=pilot_features.ema(part,fast)-pilot_features.ema(part,slow)
            s=pilot_features._smoothed(m,signal,2/(signal+1))
            return pd.DataFrame(dict(macd=m,signal=s,histogram=m-s))
        frame=without_gaps(b,macd)
        for col in frame:
            yield f"macd_{col}_{fast}_{slow}_{signal}_bp",10000*ratio(frame[col],c)
    for a,d,e in ((4,13,26),(5,13,26),(9,26,52),(18,52,104)):
        mid=lambda n:(h.rolling(n).max()+l.rolling(n).min())/2
        tenkan,kijun,span_b=mid(a),mid(d),mid(e)
        for name,level in (("tenkan",tenkan),("kijun",kijun),
                           ("span_a_visible",((tenkan+kijun)/2).shift(d)),
                           ("span_b_visible",span_b.shift(d))):
            yield f"ichimoku_{name}_{a}_{d}_{e}_bp",bp(level)
    variance={}
    for n in WINDOWS:
        vol=ret.pow(2).rolling(n).mean().pow(.5)
        variance[n]=vol
        yield f"rv_rate_{n}",vol
        lo,hi=l.rolling(n).min(),h.rolling(n).max()
        dh,dl=hi-hi.shift(n),lo-lo.shift(n)
        code=np.select([(dh>0)&(dl>0),(dh<0)&(dl<0),(dh>0)&(dl<0),(dh<0)&(dl>0)],
                       [1,-1,2,-2],default=0)
        yield f"hhll_{n}",pd.Series(code,index=c.index).where(dh.notna()&dl.notna())
        yield f"dealing_range_position_{n}",ratio(c-lo,hi-lo)
        yield f"ma_slope_sma_{n}_bp_per_min",10000*(ratio(c.rolling(n).mean(),c.rolling(n).mean().shift(n))-1)/n
        x=ret
        mean=x.rolling(n).mean()
        denominator=x.rolling(n).var(ddof=0)*n
        for lag in (k for k in (1,2,3,4,5) if k<n):
            products=(x*x.shift(lag)).rolling(n-lag).sum()
            ends=x.rolling(n-lag).sum()+x.shift(lag).rolling(n-lag).sum()
            yield f"acf_lag_{lag}_{n}", ratio(products-mean*ends+(n-lag)*mean**2,denominator)
    for small,large in combinations(WINDOWS,2):
        yield f"rv_rate_ratio_{small}_{large}",ratio(variance[small],variance[large])
        yield f"rv_rate_change_{small}_{large}",variance[small]-variance[large]
    # Named UTC calendar anchors. Incomplete intervals stay unknown until a reset.
    clock=b.index.tz_localize(None)
    for freq,name in (("D","day"),("W-SUN","week"),("M","month")):
        period=clock.to_period(freq)
        ok=b[["open","high","low","close","volume","quote_volume"]].notna().all(axis=1)
        clean=ok.groupby(period).cummin() & ((epoch_ms(b.index)-b.groupby(period).cumcount().to_numpy()*60000)==epoch_ms(period.start_time.tz_localize("UTC")))
        vwap=ratio(q.groupby(period).cumsum(),v.groupby(period).cumsum()).where(clean)
        yield f"anchored_vwap_{name}_distance_bp",bp(vwap)
        for size,buy,unit in ((v,b.taker_buy_base_volume,"base"),(q,b.taker_buy_quote_volume,"quote")):
            flow=2*buy-size
            yield f"cvd_{name}_{unit}",flow.groupby(period).cumsum().where(clean & flow.notna().groupby(period).cummin())
        end=pd.DataFrame(dict(high=h.groupby(period).cummax(),low=l.groupby(period).cummin(),close=c)).where(clean,axis=0)
        end=end.loc[~period.duplicated(keep="last")].copy()
        end.index=period[~period.duplicated(keep="last")]+1
        end=end.reindex(period)
        end.index=c.index
        p=(end.high+end.low+end.close)/3
        width=end.high-end.low
        levels=dict(p=p,r1=2*p-end.low,s1=2*p-end.high,r2=p+width,s2=p-width,
                    r3=p+2*width,s3=p-2*width,r4=p+3*width,s4=p-3*width)
        for key,z in levels.items():
            yield f"pivot_classic_{name}_{key}_bp",bp(z)
    up=l-h.shift(2)
    down=l.shift(2)-h
    good=consecutive(c,3)
    yield "fvg_up_size_bp", (10000*ratio(up.clip(lower=0),c)).where(good)
    yield "fvg_down_size_bp",(10000*ratio(down.clip(lower=0),c)).where(good)
    def ha(part):
        cp=part[["open","high","low","close"]].mean(axis=1)
        if not len(cp):
            return cp
        op=lfilter([.5],[1,-.5],cp.shift().fillna(0),zi=[(part.open.iloc[0]+part.close.iloc[0])/2])[0]
        return 10000*(ratio(cp,pd.Series(op,index=cp.index))-1)
    yield "heikin_ashi_body_bp",without_gaps(b,ha)


CATALOG_GROUPS = [
    ("COMPUTED", "Causal numeric columns. Distances from price are in basis points.",
     "ADX ATR CCI CMF DONCHIAN EFFICIENCY-RATIO EMA HMA ICHIMOKU MACD MFI REALIZED-VOL ROC RSI RV-TERM SMA STOCH STRUCT-HA STRUCT-PIVOTS TIME-HOUR TIME-WEEKDAY VOL-PERCENTILE VOLUME-MEDIAN WILLIAMS-R HHLL-STATE"),
    ("COMPUTED", "Named observed-source and UTC branches",
     "CANDLE-ENGULF CANDLE-INSIDE CVD DERIV-FUNDING-LEVEL DERIV-FUNDING-CHANGE DERIV-LONG-SHORT DERIV-OI-CHANGE DERIV-TAKER-SHARE DERIV-OI-PRICE-DIVERGENCE STRUCT-PERIOD"),
    ("PARTIAL", "Continuous geometry, minute, synthetic or named calendar branch only; alternative parameterizations or inputs required",
     "ABSORPTION AMIHUD ANCHORED-VWAP BOLLINGER CANDLE-PIN CROSS-BTC-LEAD-LAG CROSS-ETH-BTC CROSS-RELATIVE-STRENGTH DERIV-OI-WEIGHTED-FUNDING KELTNER MA-SLOPE OBV ROLLING-ACF ROLLING-KURTOSIS ROLLING-SKEW STRUCT-CORRIDOR STRUCT-FVG STRUCT-PD VWAP"),
    ("ABSENT_DATA", "Requires execution events, sub-minute tape, book, spot, other venue, calendar, metadata or whole-market observations",
     "CROSS-MARKET-BREADTH DERIV-BASIS DERIV-BOOK-IMBALANCE DERIV-FUNDING-SPREAD DERIV-LIQ-IMBALANCE DERIV-LIQ-SIDE DERIV-LIQ-SIZE DERIV-SPREAD EXCHANGE-BASIS EXCHANGE-LEADER KYLE-LAMBDA OFI SECOND-MOVE-PER-DOLLAR SECOND-TAKER-SHARE SECOND-TRADE-COUNT SECOND-TURNOVER-BURST STRUCT-SESSION TIME-MACRO-WINDOW TIME-SESSION TIME-TO-FUNDING VOLUME-PROFILE VWAP-BANDS WHALE-BIG-SMALL-SIDE WHALE-ICEBERG-LIKE WHALE-LARGE-PRINTS WHALE-PRINT-CLUSTERS"),
    ("PARAMETERS_OPEN", "Catalogue leaves a non-window model, calibration, session or event definition unresolved",
     "DELTA-DIVERGENCE DERIV-ESTIMATED-CLUSTER-DISTANCE DERIV-ESTIMATED-LIQ-MAP DERIV-ESTIMATED-MAX-PAIN GARCH HURST-RS STRUCT-BOS STRUCT-CHOCH STRUCT-EQUAL STRUCT-FIB STRUCT-OB STRUCT-ROUND VPIN"),
    ("COMPUTED", "Causal windows and source-anchored branches",
     "FISHER HIGUCHI-FD KAMA PERMUTATION-ENTROPY STRUCT-AROON STRUCT-SAR SUPERTREND"),
    ("PARTIAL","Symmetric strict confirmation; additional DC reversal parameter unresolved","STRUCT-SWINGS"),
    ("PARTIAL","1440-minute same UTC slot; smaller authorized windows have zero matched slots","VOLUME-TOD")
]



from math import factorial
try:
    from numba import njit
except ImportError:
    def njit(fn):
        return fn


@njit
def kama_kernel(c,alpha,seeds):
    out=np.full(c.size,np.nan)
    last=np.nan
    for i in range(c.size):
        if np.isnan(alpha[i]):
            last=np.nan
        elif np.isnan(last):
            last=seeds[i]
        else:
            last+=alpha[i]*(c[i]-last)
        out[i]=last
    return out


@njit
def trend_kernel(c, upper, lower):
    out=np.full(c.size,np.nan)
    old_hi=old_lo=old_line=np.nan
    for i in range(c.size):
        if not np.isfinite(upper[i]+lower[i]):
            old_hi=old_lo=old_line=np.nan
            continue
        hi,lo=upper[i],lower[i]
        if np.isnan(old_hi):
            line=hi
        else:
            if hi>=old_hi and c[i-1]<=old_hi:
                hi=old_hi
            if lo<=old_lo and c[i-1]>=old_lo:
                lo=old_lo
            if old_line==old_hi:
                line=hi if c[i]<=hi else lo
            else:
                line=lo if c[i]>=lo else hi
        out[i]=line
        old_hi,old_lo,old_line=hi,lo,line
    return out


@njit
def sar_kernel(c,h,l,start,step,cap):
    out=np.full(c.size,np.nan)
    run=0
    long=False
    af=start
    extreme=value=0.
    for i in range(c.size):
        if not np.isfinite(c[i]+h[i]+l[i]):
            run=0
            continue
        run+=1
        if run==1:
            continue
        if run==2:
            long=c[i]>=c[i-1]
            extreme=h[i] if long else l[i]
            value=l[i-1] if long else h[i-1]
            af=start
        elif long:
            value=min(value+af*(extreme-value),l[i-1],l[i-2])
            if l[i]<value:
                long=False
                value=max(extreme,h[i-1],h[i])
                extreme=l[i]
                af=start
            elif h[i]>extreme:
                extreme=h[i]
                af=min(cap,af+step)
        else:
            value=max(value+af*(extreme-value),h[i-1],h[i-2])
            if h[i]>value:
                long=True
                value=min(extreme,l[i-1],l[i])
                extreme=h[i]
                af=start
            elif l[i]<extreme:
                extreme=l[i]
                af=min(cap,af+step)
        out[i]=value
    return out


@njit
def fisher_kernel(z):
    out=np.full(z.size,np.nan)
    last=state=0.
    for i in range(z.size):
        if not np.isfinite(z[i]):
            last=state=0.
            continue
        state=.33*z[i]+.67*state
        if state>.99:
            state=.999
        elif state<-.99:
            state=-.999
        last=.5*np.log((1+state)/(1-state))+.5*last
        out[i]=last
    return out


@njit
def permutation_codes(x,m,tau):
    codes=np.full(x.size,-1,np.int32)
    tied=np.zeros(x.size,np.int32)
    for t in range((m-1)*tau,x.size):
        code=0
        valid=True
        for i in range(m):
            a=x[t-(m-1-i)*tau]
            if not np.isfinite(a):
                valid=False
                break
            digit=0
            for j in range(i+1,m):
                b=x[t-(m-1-j)*tau]
                if a==b:
                    tied[t]=1
                digit+=int(a>b)
            code=code*(m-i)+digit
        if valid:
            codes[t]=code
    return codes,tied


@njit
def entropy_kernel(codes,tied,cardinality,w):
    out=np.full(codes.size,np.nan)
    ties=np.full(codes.size,np.nan)
    hist=np.zeros(cardinality,np.int32)
    score=np.zeros(w+1)
    for i in range(1,w+1):
        score[i]=i*np.log2(i)
    total=0.
    good=ties_count=0
    for i in range(codes.size):
        if i>=w and codes[i-w]>=0:
            k=codes[i-w]
            total+=score[hist[k]-1]-score[hist[k]]
            hist[k]-=1
            good-=1
            ties_count-=tied[i-w]
        k=codes[i]
        if k>=0:
            total+=score[hist[k]+1]-score[hist[k]]
            hist[k]+=1
            good+=1
            ties_count+=tied[i]
        if good==w:
            out[i]=max(0.,np.log2(w)-total/w)
            ties[i]=ties_count/w
    return out,ties


def confirmed_swings(b,n):
    hi,lo=b.high,b.low
    # Candidate t-n is compared with the n bars strictly before and after it.
    eligible=consecutive(b.close,2*n+1)
    ph=hi.shift(n)
    pl=lo.shift(n)
    yes_h=(ph>hi.shift(n+1).rolling(n).max()) & (ph>hi.rolling(n).max())
    yes_l=(pl<lo.shift(n+1).rolling(n).min()) & (pl<lo.rolling(n).min())
    segments=(~b.close.notna()).cumsum()
    return (ph.where(yes_h & eligible).groupby(segments).ffill(),
            pl.where(yes_l & eligible).groupby(segments).ffill())


def advanced_families(b):
    h,l,c=b.high,b.low,b.close
    for n in (5,10,20):
        mid=(h+l)/2
        a,hi=mid.rolling(n).min(),mid.rolling(n).max()
        z=(2*ratio(mid-a,hi-a)-1).mask(hi==a,0.)
        fish=pd.Series(fisher_kernel(z.to_numpy()),index=c.index)
        yield f"fisher_{n}",fish
        yield f"fisher_trigger_{n}",fish.shift().where(fish.notna())
        atr=without_gaps(b,lambda part:pilot_features.atr(part,n))
        for mult in (1.5,3,6):
            trend=pd.Series(trend_kernel(c.to_numpy(),(mid+mult*atr).to_numpy(),
                                          (mid-mult*atr).to_numpy()),index=c.index)
            yield f"supertrend_{n}_{mult:g}_distance_bp",10000*(ratio(c,trend)-1)
    for n in WINDOWS:
        move=c.diff().abs().rolling(n).sum()
        er=ratio(c.diff(n).abs(),move).mask(move==0,0.)
        seeds=c.rolling(n).mean().to_numpy()
        for fast in (1,2,4):
            for slow in (15,30,60):
                a=(er*(2/(fast+1)-2/(slow+1))+2/(slow+1))**2
                line=pd.Series(kama_kernel(c.to_numpy(),a.to_numpy(),seeds),index=c.index)
                yield f"kama_{n}_{fast}_{slow}_distance_bp",10000*(ratio(c,line)-1)
        ph,pl=confirmed_swings(b,n)
        yield f"strict_confirmed_high_{n}_distance_bp",10000*(ratio(c,ph)-1)
        yield f"strict_confirmed_low_{n}_distance_bp",10000*(ratio(c,pl)-1)
    for n in (7,12,13,14,25,28,50):
        # Most recent tied extreme is used.
        for key,x in (("up",h),("down",-l)):
            extrema=x.rolling(n+1).max()
            # Rolling argmax age through a monotonic deque.
            age=aroon_ages(x.to_numpy(),n)
            yield f"aroon_{key}_{n}",pd.Series(100*(n-age)/n,index=c.index).where(extrema.notna())
    for af in (.01,.02,.04):
        for step in (.01,.02,.04):
            for cap in (.1,.2,.4):
                value=pd.Series(sar_kernel(c.to_numpy(),h.to_numpy(),l.to_numpy(),af,step,cap),index=c.index)
                yield f"sar_{af:g}_{step:g}_{cap:g}_distance_bp",10000*(ratio(c,value)-1)
    logp=np.log(c.where(c>0))
    for n in WINDOWS:
        lengths={}
        for k in range(1,min(20,n//2)+1):
            diffs=logp.diff(k).abs()
            phases=np.empty(len(c))
            # For each possible oldest-to-newest alignment, sum complete stride-k steps.
            for j in range(k):
                xs=diffs.iloc[j::k]
                count=(n-1)//k
                phases[j::k]=xs.rolling(count).sum().to_numpy()
            longsum=pd.Series(phases,index=c.index)
            total=pd.Series(0.,index=c.index)
            for d in range(k):
                count=(n-1-d)//k
                series=longsum
                if count<(n-1)//k:
                    series=longsum-diffs.shift(count*k)
                total+=series.shift(d)/count
            length=total*(n-1)/(k**3)
            lengths[k]=np.log(length.where(length>0))
            if k in (5,10,20):
                xx=np.log(1/np.arange(1,k+1))
                slope=sum((xx[i]-xx.mean())*lengths[i+1] for i in range(k))/np.sum((xx-xx.mean())**2)
                yield f"higuchi_fd_{n}_{k}",slope.where(consecutive(c,n))
    for order in (2,3,4,5,6,7):
        for lag in (1,2):
            codes,tied=permutation_codes(logp.to_numpy(),order,lag)
            size=factorial(order)
            for n in WINDOWS:
                count=n-(order-1)*lag
                if count<=0:
                    continue
                ent,ties=entropy_kernel(codes,tied,size,count)
                ok=consecutive(c,n)
                entropy=pd.Series(ent,index=c.index).where(ok)
                yield f"perm_entropy_{order}_{lag}_{n}",entropy
                yield f"perm_entropy_norm_{order}_{lag}_{n}",entropy/np.log2(size)
                yield f"perm_entropy_per_symbol_{order}_{lag}_{n}",entropy/(order-1)
                yield f"perm_entropy_tie_share_{order}_{lag}_{n}",pd.Series(ties,index=c.index).where(ok)
    # 1440 minutes is the only requested lookback containing an earlier same-clock slot.
    yield "volume_tod_prior_day_ratio",ratio(b.volume,b.volume.shift(1440))
    yield "turnover_tod_prior_day_ratio",ratio(b.quote_volume,b.quote_volume.shift(1440))


@njit
def aroon_ages(x,n):
    queue=np.empty(x.size,np.int64)
    age=np.full(x.size,np.nan)
    a=z=0
    for i in range(len(x)):
        if not np.isfinite(x[i]):
            a=z=0
            continue
        while z>a and queue[a]<i-n:
            a+=1
        while z>a and x[queue[z-1]]<=x[i]:
            z-=1
        queue[z]=i
        z+=1
        age[i]=i-queue[a]
    return age



from numba import njit


@njit
def rs_blocks(x, n):
    # For each possible trailing block, use DDof=1 and exclude flat blocks.
    out = np.full(len(x), np.nan)
    for i in range(n - 1, len(x)):
        sample = x[i-n+1:i+1]
        mu = np.mean(sample)
        if not np.isfinite(mu):
            continue
        level = 0.
        bottom = np.inf
        top = -np.inf
        sq = 0.
        for value in sample:
            d = value-mu
            sq += d*d
            level += d
            bottom = min(bottom,level)
            top = max(top,level)
        if sq > 0:
            out[i] = (top-bottom)/np.sqrt(sq/(n-1))
    return out


def extra_catalog(b):
    windows = (5,15,60,240,1440)
    close, high, low = b.close,b.high,b.low
    logret = np.log(close).diff()
    signed = 2*b.taker_buy_base_volume-b.volume
    for n in windows:
        change = np.log(close/close.shift(n)).where(logret.rolling(n).count()==n)
        signed_sum = signed.rolling(n).sum()
        previous_rv = logret.pow(2).rolling(n).sum().shift(n).pow(0.5)
        previous_volume = b.volume.rolling(n).sum().shift(n)
        yield f"delta_price_logret_{n}",change
        yield f"delta_signed_base_{n}",signed_sum
        yield f"delta_price_vs_prior_rv_{n}",change/previous_rv.replace(0,np.nan)
        yield f"delta_flow_vs_prior_volume_{n}",signed_sum/previous_volume.replace(0,np.nan)
        # Exact zero-threshold branch. Scaled components support other thresholds downstream.
        valid = change.notna() & signed_sum.notna() & previous_volume.notna() & previous_rv.notna()
        yield f"delta_bull_k0_{n}",((change<0)&(signed_sum>0)).astype(float).where(valid)
        yield f"delta_bear_k0_{n}",((change>0)&(signed_sum<0)).astype(float).where(valid)
        # Strict symmetric pivots become available n bars after the extremum.
        hh = high.shift(n)
        ll = low.shift(n)
        hi = (hh>high.rolling(n).max()) & (hh>high.shift(n+1).rolling(n).max())
        lo = (ll<low.rolling(n).min()) & (ll<low.shift(n+1).rolling(n).min())
        group = (high.isna()|low.isna()|close.isna()).cumsum()
        upper = hh.where(hi).groupby(group,sort=False).ffill()
        lower = ll.where(lo).groupby(group,sort=False).ffill()
        order = pd.Series(np.arange(len(b)),index=b.index)
        last_hi = order.where(hi).groupby(group,sort=False).ffill()
        last_lo = order.where(lo).groupby(group,sort=False).ffill()
        direction = last_hi>last_lo
        valid = last_hi.notna() & last_lo.notna() & last_hi.ne(last_lo)
        end = upper.where(direction,lower).where(valid)
        start = lower.where(direction,upper).where(valid)
        for ratio in (0.,0.236,0.382,0.618,1.):
            level = end-ratio*(end-start)
            suffix = str(ratio).replace(".","p")
            yield f"fib_signed_log_bp_{suffix}_{n}",10000*np.log(close/level)
            yield f"fib_exact_touch_{suffix}_{n}",((low<=level)&(level<=high)).astype(float).where(level.notna()&close.notna())
    # Scale set = all task-specified minute windows no longer than the fit window.
    rs = {k:pd.Series(rs_blocks(logret.to_numpy(dtype=float),k),index=b.index) for k in windows}
    for size in windows[1:]:
        xs = []
        ys = []
        for n in windows:
            if n>size:
                break
            blocks = size//n
            tail = size%n
            # The oldest block starts at t-size+1. Discard the newest partial block.
            v = rs[n].shift(tail)
            pos = np.arange(len(v))%n
            averages = v.groupby(pos,sort=False).rolling(blocks,min_periods=1).mean().reset_index(level=0,drop=True).reindex(b.index)
            ys.append(np.log(averages.where(averages>0)))
            xs.append(np.log(n))
        y = pd.concat(ys,axis=1).to_numpy()
        valid = np.isfinite(y)
        count = valid.sum(axis=1)
        x = np.asarray(xs)[None,:]
        sx = (valid*x).sum(axis=1)
        sy = np.nansum(y,axis=1)
        denom = count*(valid*x*x).sum(axis=1)-sx*sx
        numer = count*np.nansum(y*x,axis=1)-sx*sy
        slope = np.divide(numer,denom,out=np.full(len(y),np.nan),where=(count>=2)&(denom>0))
        yield f"hurst_rs_catalog_scales_{size}",pd.Series(slope,index=b.index).where(logret.rolling(size).count()==size)


def extra_catalog_status():
    notes = {
        "DELTA-DIVERGENCE": ("PARTIAL","Return and signed base flow, both normalized threshold inputs, and the zero-threshold flags. Positive kR/kD grid unspecified."),
        "HURST-RS": ("COMPUTED","Uncorrected OLS, nonoverlapping blocks from oldest, all authorized scales within each window. Window 5 has only one scale and is undefined."),
        "STRUCT-FIB": ("PARTIAL","Five documented retracement ratios; symmetric strict pivot confirmation, distance and exact touch. Extension ratios and tolerance open."),
        "GARCH": ("PARAMETERS_OPEN","Fit window branches known; refit cadence and registration of fit timestamps across chunks unresolved."),
        "DERIV-ESTIMATED-LIQ-MAP": ("PARAMETERS_OPEN","Per-side owner leverage distributions, margin tiers, cohort survival, and price-bin widths missing."),
        "DERIV-ESTIMATED-CLUSTER-DISTANCE": ("PARAMETERS_OPEN","Requires scenario map and mass cutoff."),
        "DERIV-ESTIMATED-MAX-PAIN": ("PARAMETERS_OPEN","Scenario map, objective and bounds unresolved."),
        "STRUCT-BOS": ("PARAMETERS_OPEN","Break buffer, swing-state and competing break priority unresolved."),
        "STRUCT-CHOCH": ("PARAMETERS_OPEN","Protected swing selection and break buffer unresolved."),
        "STRUCT-EQUAL": ("PARAMETERS_OPEN","Cluster span, age, separation and penetration thresholds unresolved."),
        "STRUCT-OB": ("PARAMETERS_OPEN","Impulse start, BOS qualifier, displacement, expiry and mitigation unresolved."),
        "STRUCT-ROUND": ("PARAMETERS_OPEN","Tick-compatible step and shifted-lattice control unresolved."),
        "VPIN": ("PARAMETERS_OPEN","ADV days and bucket capacity recalibration schedule unresolved; aggressor trade ordering unavailable.")
    }
    return [dict(feature="F-"+k,status=s,detail=d) for k,(s,d) in notes.items()]


# Year-level reducer. IC ranks use float64. Panel storage uses float32.
def feature_ic_rows(symbol, name, values, sample_targets, year):
    for h, (locations, returns) in sample_targets.items():
        feature = values[locations]
        use = np.isfinite(feature) & np.isfinite(returns)
        x, y = feature[use], returns[use]
        n = len(x)
        means = np.full(10, np.nan)
        ic = np.nan
        if n:
            rank = rankdata(x, method="average")
            # Ties stay together. Empty deciles remain missing.
            decile = np.minimum(((rank-0.5)*10/n).astype(int),9)
            counts = np.bincount(decile,minlength=10)
            totals = np.bincount(decile, weights=y,minlength=10)
            np.divide(totals, counts, out=means, where=counts>0)
            if n>1 and x.min()<x.max() and y.min()<y.max():
                ry = rankdata(y, method="average")
                rx = rank - rank.mean()
                ry -= ry.mean()
                ic = np.sum(rx*ry) / np.sqrt(np.sum(rx*rx)*np.sum(ry*ry))
        yield dict(symbol=symbol,feature=name,branch="all hours",horizon_min=h,year=year,
                   n=n,ic_spearman=ic,**{f"dec_mean_bp_{i+1}":v for i,v in enumerate(means)},
                   spread_top_bottom_bp=means[-1]-means[0])


def compute_atlas(symbol, bars, btc, eth, mark, index, premium, metrics, funding, year, listing_ms, delisted, core):
    if bars.empty:
        raise ValueError(f"{symbol} has no bars in worker interval")
    for frame in (bars, btc, eth, mark, index, premium, metrics, funding):
        if not isinstance(frame.index,pd.DatetimeIndex) or frame.index.tz is None:
            raise ValueError("UTC timestamps required")
        if frame.index.has_duplicates or not frame.index.is_monotonic_increasing:
            raise ValueError("duplicate or unordered source timestamps")
    dates = pd.date_range(bars.index.min(),bars.index.max(),freq="min",tz="UTC")
    if len(dates.intersection(bars.index)) != len(bars):
        raise ValueError("non-minute kline timestamps")
    frames = [frame.reindex(dates) for frame in (bars,btc,eth,mark,index,premium)]
    bars = frames[0]
    target, affected = atlas_targets(bars,funding)
    times = epoch_ms(dates)
    valid = (dates.year==year) & (times<SEAL_MS) & bars.close.notna().to_numpy()
    def positions(h):
        return np.flatnonzero(valid & ((times//MINUTE_MS)%h==0))
    panels = {h:{} for h in ((60,15) if core else (60,))}
    offsets = {h:positions(h) for h in panels}
    samples = {h:(positions(h),target[f"fwd_ret_{h}_bp"].to_numpy()[positions(h)]) for h in HORIZONS}
    ic = []
    statuses = catalogue_status()
    for name, series in all_numeric_families(frames, metrics, funding, listing_ms):
        values = np.asarray(series, dtype="float64")
        if len(values)!=len(dates):
            raise ValueError(f"misaligned feature {name}")
        values = np.where(np.isfinite(values), values, np.nan)
        if name in panels[60]:
            raise ValueError(f"duplicate feature {name}")
        for h,panel in panels.items():
            panel[name]=values[offsets[h]].astype("float32")
        ic.extend(feature_ic_rows(symbol,name,values,samples,year))
    result = {}
    for h,panel in panels.items():
        where = offsets[h]
        result[h] = pd.DataFrame(dict(symbol=np.repeat(symbol,len(where)),ts_utc=times[where]+MINUTE_MS,
                                      **panel,**{k:target[k].to_numpy()[where] for k in target},
                                      delisted=np.full(len(where),int(delisted),dtype="uint8")))
    return (result[60],result.get(15),pd.DataFrame(ic),statuses,
            {str(h):int(np.count_nonzero(mask & valid)) for h,mask in affected.items()})


def all_numeric_families(frames, metrics, funding, listing_ms):
    yield from numeric_features(*frames,metrics,funding,listing_ms)
    yield from additional_families(frames[0], frames[1], frames[2])
    yield from advanced_families(frames[0])
    yield from extra_catalog(frames[0])


def catalogue_status():
    items = {"F-"+name:dict(feature="F-"+name, status=status, detail=why)
             for status, why, names in CATALOG_GROUPS for name in names.split()}
    items.update({item["feature"]:item for item in extra_catalog_status()})
    return list(items.values())



import argparse
import calendar
import concurrent.futures
import contextlib
import csv
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
import zipfile

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

SEAL_DATE = dt.date(2025, 11, 14)
SEAL_MS = 1763164800000
DATASETS = ("klines", "markPriceKlines", "indexPriceKlines", "premiumIndexKlines", "fundingRate", "metrics")
KLINE_FIELDS = "open_time open high low close volume close_time quote_volume trades taker_buy_base_volume taker_buy_quote_volume ignore".split()
METRIC_FIELDS = "create_time symbol sum_open_interest sum_open_interest_value count_toptrader_long_short_ratio sum_toptrader_long_short_ratio count_long_short_ratio sum_taker_long_short_vol_ratio".split()
FUNDING_FIELDS = ["calc_time", "funding_interval_hours", "last_funding_rate"]
RAW_NAMES = {"metrics": "metrics", "fundingRate": "funding", "premiumIndexKlines": "premium1m"}


def expected_columns(dataset):
    if dataset == "metrics":
        return METRIC_FIELDS
    if dataset == "fundingRate":
        return FUNDING_FIELDS
    return KLINE_FIELDS


def file_sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def each_day(first, last):
    for offset in range((last - first).days + 1):
        yield first + dt.timedelta(days=offset)


def source_prefix(symbol, dataset, cadence):
    interval = "1m/" if dataset.endswith("Klines") or dataset == "klines" else ""
    return f"data/futures/um/{cadence}/{dataset}/{symbol}/{interval}"


def binance_key(symbol, dataset, period):
    cadence = "monthly" if len(period) == 7 else "daily"
    middle = "1m" if dataset in DATASETS[:4] else dataset
    return source_prefix(symbol, dataset, cadence) + f"{symbol}-{middle}-{period}.zip"


def archive_month(key):
    return re.search(r"-(\d{4}-\d{2})(?:-\d{2})?\.zip$",key)[1]


def checked_get(url, target=None):
    for attempt in range(4):
        try:
            with urllib.request.urlopen(url, timeout=60) as response:
                if target is None:
                    return response.read()
                with target.open("wb") as stream:
                    shutil.copyfileobj(response, stream, length=262144)
                return
        except (OSError, EOFError) as error:
            if getattr(error, "code", 0) in (403, 404) or attempt == 3:
                raise
            time.sleep(2**attempt)


def list_keys(prefix):
    # This request retrieves object names, never archive payloads.
    params = {"list-type": "2", "prefix": prefix}
    found = set()
    while True:
        xml = checked_get(ARCHIVE_HOSTS[1] + "?" + urllib.parse.urlencode(params))
        page = ET.fromstring(xml)
        if not page.tag.endswith("ListBucketResult"):
            raise ValueError("Unexpected bucket-list response")
        found.update(x.text for x in page.findall("{*}Contents/{*}Key") if x.text.endswith(".zip"))
        if page.findtext("{*}IsTruncated", "false") != "true":
            return found
        cursor = page.findtext("{*}NextContinuationToken")
        if not cursor or params.get("continuation-token") == cursor:
            raise RuntimeError("Bucket listing has no advancing cursor")
        params["continuation-token"] = cursor


def safe_receipts(root):
    verified = {}
    with (root / "receipts.jsonl").open("rb") as stream:
        for line in stream:
            if not line.endswith(b"\n"):
                break
            row = json.loads(line)
            if row.get("status") != "ok":
                continue
            candidate = row.get("path") or row.get("local_path") or row.get("dest")
            if not candidate:
                continue
            path = Path(candidate)
            if not path.is_absolute():
                continue
            path = path.resolve()
            if not path.is_relative_to(root) or not path.is_file() or path.suffix != ".zip":
                continue
            if path.stat().st_size != int(row["bytes"]):
                continue
            key = row.get("key") or row.get("source_key") or urllib.parse.urlparse(row.get("url", "")).path.lstrip("/")
            if not key:
                # The public archive uniquely identifies each dataset and period.
                for dataset in DATASETS:
                    if dataset not in path.relative_to(root).parts:
                        continue
                    match = re.fullmatch(r"([A-Z0-9_]+)-(?:1m|metrics|fundingRate)-(\d{4}-\d{2}(?:-\d{2})?)\.zip", path.name)
                    if match:
                        key = binance_key(match[1], dataset, match[2])
                        break
            if key:
                verified[key] = (path, row.get("sha256"))
    return verified


def choose_keys(symbol, dataset, first, last, local):
    def inventory(cadence):
        prefix = source_prefix(symbol, dataset, cadence)
        return {key for key in local if key.startswith(prefix)} if local is not None else list_keys(prefix)
    monthly = inventory("monthly") if dataset != "metrics" else set()
    daily = None
    keys = []
    current = first.replace(day=1)
    while current <= last:
        month_end = current.replace(day=calendar.monthrange(current.year, current.month)[1])
        mkey = binance_key(symbol, dataset, current.strftime("%Y-%m"))
        if month_end <= SEAL_DATE and mkey in monthly:
            keys.append(mkey)
        elif dataset != "fundingRate":
            if daily is None:
                daily = inventory("daily")
            for day in each_day(max(current, first), min(last, month_end)):
                key = binance_key(symbol, dataset, day.isoformat())
                if key in daily:
                    keys.append(key)
        current = month_end + dt.timedelta(days=1)
    return keys


@contextlib.contextmanager
def verified_archive(key, tmp, local):
    if local is not None:
        path, expected = local[key]
        digest = file_sha(path)
        if expected and expected.lower() != digest:
            raise ValueError(f"Local digest mismatch {key}")
        yield path, digest
        return
    path = tmp / (hashlib.sha256(key.encode()).hexdigest() + ".zip")
    encoded = urllib.parse.quote(key, safe="/")
    try:
        failures = []
        for base in ARCHIVE_HOSTS:
            try:
                expected = checked_get(base + encoded + ".CHECKSUM").decode("ascii").split()[0].lower()
                if not re.fullmatch("[0-9a-f]{64}", expected):
                    raise ValueError("Invalid archive checksum file")
                checked_get(base + encoded, path)
                digest = file_sha(path)
                if digest != expected:
                    raise ValueError("Archive SHA-256 mismatch")
                break
            except (OSError, ValueError, IndexError) as error:
                failures.append(str(error))
        else:
            raise RuntimeError(f"{key}: {' | '.join(failures)}")
        yield path, digest
    finally:
        path.unlink(missing_ok=True)


def timestamp_ms(series, dataset):
    if dataset == "metrics":
        timestamps = pd.to_datetime(series, format="mixed", utc=True, errors="raise")
        return timestamps.astype("datetime64[ns, UTC]").astype("int64").to_numpy() // 1_000_000
    numbers = pd.to_numeric(series, errors="raise").to_numpy(dtype=np.int64)
    return np.where(numbers >= 10**15, numbers // 1000, numbers)


def fetch_one(task, tmp, local):
    symbol, dataset, key = task
    fields = expected_columns(dataset)
    part = tmp / (hashlib.sha256(key.encode()).hexdigest() + ".parquet")
    dropped = 0
    earliest = None
    latest = None
    schema = pa.schema([(name, pa.string()) for name in fields] + [("time_ms", pa.int64())])
    with verified_archive(key, tmp, local) as (path, digest):
        size = path.stat().st_size
        with zipfile.ZipFile(path) as archive, pq.ParquetWriter(part, schema, compression="zstd") as writer:
            files = [member for member in archive.namelist() if member.lower().endswith(".csv")]
            if len(files) != 1:
                raise ValueError(f"{key}: expected one CSV")
            with archive.open(files[0]) as member:
                first_line = member.readline().decode("utf-8-sig").strip().split(",")
            has_header = first_line[0].lower() in (fields[0], "timestamp", "open time")
            if len(first_line) != len(fields):
                raise ValueError(f"{key}: expected {len(fields)} fields, found {len(first_line)}")
            if dataset in ("fundingRate","metrics") and has_header and first_line != fields:
                if set(first_line) != set(fields):
                    raise ValueError(f"{key}: unsupported columns {first_line}")
            names = first_line if has_header and dataset in ("fundingRate","metrics") else fields
            with archive.open(files[0]) as member:
                chunks = pd.read_csv(member, names=names, skiprows=int(has_header), dtype=str, na_filter=False, chunksize=8192)
                for chunk in chunks:
                    chunk["time_ms"] = timestamp_ms(chunk[fields[0]], dataset)
                    keep = chunk["time_ms"] < SEAL_MS
                    dropped += int((~keep).sum())
                    chunk = chunk.loc[keep]
                    if not chunk.empty:
                        lo, hi = int(chunk.time_ms.min()), int(chunk.time_ms.max())
                        earliest = lo if earliest is None else min(earliest, lo)
                        latest = hi if latest is None else max(latest, hi)
                        writer.write_table(pa.Table.from_pandas(chunk, schema=schema, preserve_index=False))
    return dict(symbol=symbol, dataset=dataset, key=key, bytes=size, sha256=digest, part=part, low=earliest, high=latest, dropped=dropped)


def epoch(day):
    return int(pd.Timestamp(day, tz="UTC").timestamp() * 1000)


def utc_date(ms):
    return dt.datetime.fromtimestamp(ms / 1000, tz=dt.timezone.utc).date()


def iso_ms(ms):
    return dt.datetime.fromtimestamp(int(ms) / 1000, tz=dt.timezone.utc).isoformat()


def fields_for_calc(dataset):
    if dataset == "fundingRate":
        return ["last_funding_rate", "funding_interval_hours"]
    if dataset == "metrics":
        return METRIC_FIELDS[2:]
    if dataset in ("markPriceKlines", "indexPriceKlines","premiumIndexKlines"):
        return ["close"]
    return ["open", "high", "low", "close", "volume", "quote_volume", "trades", "taker_buy_base_volume", "taker_buy_quote_volume"]


def frame_for(parts, dataset, start, stop):
    fields = fields_for_calc(dataset)
    frames = []
    for rec in parts:
        if rec["low"] is None or rec["low"] >= stop or rec["high"] < start:
            continue
        table = pq.read_table(rec["part"], columns=["time_ms", *fields], filters=[("time_ms", ">=", start), ("time_ms", "<", stop)])
        if not table.num_rows:
            continue
        frame = table.to_pandas().set_index("time_ms")
        for field in fields:
            clean = frame[field].replace({"": np.nan, "null": np.nan, "NULL": np.nan, "NaN": np.nan})
            frame[field] = pd.to_numeric(clean, errors="raise")
        frames.append(frame)
    data = pd.concat(frames).sort_index() if frames else pd.DataFrame(columns=fields, dtype=np.float64)
    if data.index.has_duplicates:
        # Binance metrics can have repeated observations at a timestamp. Exact
        # repeats are one observation; conflicting revisions have unknown order.
        dup = data[data.index.duplicated(keep=False)]
        conflict = (dup.groupby(level=0).nunique(dropna=False) > 1).any(axis=1)
        data = data.loc[~data.index.duplicated(keep="first")].copy()
        data.loc[conflict.index[conflict], :] = np.nan
    data.index = pd.DatetimeIndex(pd.to_datetime(data.index, unit="ms", utc=True))
    return data.rename(columns={"last_funding_rate": "funding_rate"})


def raw_output(parts, dataset, dest):
    schema = pa.schema([(name, pa.string()) for name in expected_columns(dataset)])
    with pq.ParquetWriter(dest, schema, compression="zstd") as writer:
        for rec in parts:
            for batch in pq.ParquetFile(rec["part"]).iter_batches(batch_size=65536, columns=schema.names):
                writer.write_batch(batch)


def funding_completeness(timestamps, hours, first, last, reject_interior=False):
    observed = {}
    duplicate_count = 0
    for when, duration in zip(timestamps, hours, strict=True):
        # Funding archives record small timing offsets around the settlement
        # minute. Normalization is confined to coverage accounting.
        slot = (int(when) + 30000) // 60000 * 60000
        interval = int(float(duration) * 3600000)
        if interval <= 0 or interval % 60000:
            raise ValueError(f"Invalid funding duration at {when}: {duration}")
        if slot in observed:
            duplicate_count += 1
            if reject_interior:
                raise ValueError(f"NEEDS_FULL_RECOMPUTE duplicate funding slot at {iso_ms(slot)}")
            if observed[slot] != interval:
                raise ValueError(f"Conflicting funding intervals at nominal slot {iso_ms(slot)}")
        observed[slot] = interval
    if duplicate_count:
        print(f"Funding completeness found {duplicate_count} duplicate nominal observations",flush=True)
    if not observed:
        return {}
    ordered = sorted(observed)
    first_slot = ordered[0]
    bound = epoch(last + dt.timedelta(days=1))
    expected = dict(observed)
    prev = epoch(utc_date(first_slot)) - 1
    unknown_days = set()
    for slot in ordered:
        # The interval attached to this settlement describes the period ending
        # here. This lets a change in cadence take effect at the observed event.
        duration = observed[slot]
        if prev in observed and slot-prev != duration:
            if reject_interior:
                raise ValueError(f"NEEDS_FULL_RECOMPUTE funding spacing {iso_ms(prev)} to {iso_ms(slot)}; "
                                 f"elapsed_minutes={(slot-prev)//60000}, ending_interval_minutes={duration//60000}")
            uncertain = (slot-prev) % duration != 0 or duration != observed[prev]
        else:
            uncertain = False
        if uncertain:
            unknown_days.update(each_day(utc_date(prev+1),utc_date(slot-1)))
        else:
            for absent in range(slot-duration, prev, -duration):
                expected[absent] = duration
        prev = slot
    final_slot = ordered[-1]
    for absent in range(final_slot+observed[final_slot],bound,observed[final_slot]):
        expected[absent] = observed[final_slot]
    per_day = {}
    for slot, interval in sorted(expected.items()):
        day = utc_date(slot)
        if day < first or day > last:
            continue
        counts = per_day.setdefault(day,[0,0,0,"",""])
        counts[1] += 1
        if slot in observed:
            counts[0] += 1
        else:
            counts[2] += interval // 60000
            stamp = iso_ms(slot)
            if not counts[3]:
                counts[3] = stamp
            counts[4] = stamp
    for day in unknown_days:
        if first <= day <= last:
            count = per_day.get(day,[0])[0]
            per_day[day] = [count,"","","",""]
    return per_day


def make_gaps(symbol, dataset, parts, first, last, writer):
    # Keep only overlapping source metadata in the month cursor. Read the
    # timestamp column without materializing price and volume history.
    indexed = {}
    source_keys = {rec["key"] for rec in parts}
    for rec in parts:
        if rec["low"] is None:
            continue
        for day in each_day(utc_date(rec["low"]), utc_date(rec["high"])):
            indexed.setdefault(day.strftime("%Y-%m"), {})[rec["key"]] = rec
    if dataset == "fundingRate":
        times, hours = [], []
        for rec in parts:
            tab = pq.read_table(rec["part"],columns=["time_ms","funding_interval_hours"])
            times.extend(tab["time_ms"].to_pylist())
            hours.extend(tab["funding_interval_hours"].to_pylist())
        calendar_rows = funding_completeness(times,hours,first,last)
        for day in each_day(first,last):
            month = day.strftime("%Y-%m")
            source = binance_key(symbol,dataset,month) if month < "2025-11" else ""
            writer.writerow([symbol,dataset,day,*calendar_rows.get(day,[0,"","","",""]),source])
        return
    active_month = None
    timestamps = np.empty(0, dtype=np.int64)
    for day in each_day(first, last):
        month = day.strftime("%Y-%m")
        if month != active_month:
            active_month = month
            group = indexed.get(month, {})
            utc_blocks = []
            bounds = []
            for rec in group.values():
                tab = pq.read_table(rec["part"], columns=["time_ms"])
                utc_blocks.append(tab["time_ms"].to_numpy())
                bounds.append((utc_date(rec["low"]), utc_date(rec["high"]), rec["key"]))
            raw_times = np.concatenate(utc_blocks) if utc_blocks else np.empty(0, dtype=np.int64)
            timestamps = np.unique(raw_times)
        start = epoch(day)
        end = start + 86400000
        a, b = np.searchsorted(timestamps, [start, end])
        seen = timestamps[a:b]
        source = "|".join(key for lo, hi, key in bounds if lo <= day <= hi)
        if not source:
            monthly_key = binance_key(symbol, dataset, month)
            if monthly_key in source_keys or (dataset == "fundingRate" and month < "2025-11"):
                source = monthly_key
            elif dataset != "fundingRate":
                source = binance_key(symbol, dataset, day.isoformat())
        step = 300000 if dataset == "metrics" else 60000
        expected = np.arange(start, end, step)
        missing = np.setdiff1d(expected, seen, assume_unique=True)
        missing_duration = len(missing) * (step // 60000)
        writer.writerow([symbol, dataset, day, len(seen), len(expected), missing_duration,
                         iso_ms(missing[0]) if len(missing) else "", iso_ms(missing[-1]) if len(missing) else "",source])


def combine_panels(parts, dest, kind):
    if not parts:
        return
    merged = dest / (kind + ".parquet")
    with pq.ParquetWriter(merged, pq.read_schema(parts[0]), compression="zstd") as writer:
        for part in parts:
            for batch in pq.ParquetFile(part).iter_batches(batch_size=2048):
                writer.write_batch(batch)
    limit = 90000000 if kind.startswith("panel15_") else 449999999
    if merged.stat().st_size > limit:
        merged.unlink()
        for part in parts:
            if part.stat().st_size >= 450000000:
                raise ValueError(f"Yearly panel exceeds file limit {part.name}")
            shutil.copyfile(part, dest / part.name)


def atlas_worker(args):
    symbol = args.symbol
    if not symbol or not re.fullmatch(r"[A-Z0-9_\u0080-\uffff]+USDT", symbol):
        raise ValueError("Invalid USD-M symbol")
    last = dt.date.fromisoformat(args.last) if args.last else SEAL_DATE
    if last > SEAL_DATE:
        raise ValueError("Requested range crosses seal")
    dest = args.output.resolve()
    dest.mkdir(parents=True, exist_ok=True)
    if any(dest.iterdir()):
        raise FileExistsError("Output directory must be empty")
    started = dt.datetime.now(dt.timezone.utc).isoformat()
    local = safe_receipts(args.local_root.resolve()) if args.local_root else None
    jobs = []
    listing_start = dt.date(2019, 1, 1)
    work = [(symbol, dataset) for dataset in DATASETS] + [(ref, "klines") for ref in ("BTCUSDT", "ETHUSDT") if ref != symbol]
    with tempfile.TemporaryDirectory(dir=dest.parent) as temp:
        temp = Path(temp)
        parts = {item: [] for item in work}
        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
            results = {pool.submit(choose_keys, sym, dataset, listing_start, last, local): (sym,dataset) for sym,dataset in work}
            for result in concurrent.futures.as_completed(results):
                sym, dataset = results[result]
                jobs.extend((sym, dataset, key) for key in result.result())
        # Reference series only need the symbol history and the calendar
        # warm-up preceding its first year. A one-day tail crosses New Year.
        own_keys = [key for sym, dataset, key in jobs if sym == symbol and dataset == "klines"]
        if own_keys:
            first_year = min(int(archive_month(key)[:4]) for key in own_keys)
            warm_from = f"{first_year-1}-12"
            jobs = [(sym,dataset,key) for sym,dataset,key in jobs if sym == symbol or archive_month(key) >= warm_from]
        with concurrent.futures.ThreadPoolExecutor(max_workers=16 if not args.local_root else 2) as pool:
            futures = [pool.submit(fetch_one, task, temp, local) for task in jobs]
            for number, result in enumerate(concurrent.futures.as_completed(futures), start=1):
                rec = result.result()
                parts[rec["symbol"],rec["dataset"]].append(rec)
                if number % 200 == 0:
                    print(f"{symbol} source keys {number}/{len(jobs)}", flush=True)
        for group in parts.values():
            group.sort(key=lambda rec: (rec["low"] or 0,rec["key"]))
        archived_bars = [rec for rec in parts[symbol,"klines"] if rec["low"] is not None]
        if not archived_bars:
            raise RuntimeError(f"No verified trade archive available for {symbol}")
        listing = min(rec["low"] for rec in archived_bars)
        first = utc_date(listing)
        last_active = min(last, utc_date(max(rec["high"] for rec in archived_bars)))
        for dataset, raw in RAW_NAMES.items():
            raw_output(parts[symbol,dataset], dataset, dest / f"raw_{symbol}_{raw}.parquet")
        with (dest / f"gaps_{symbol}.csv").open("w", newline="", encoding="utf-8") as stream:
            gaps = csv.writer(stream)
            gaps.writerow("symbol dataset date rows expected missing_minutes first_missing_utc last_missing_utc source_key".split())
            for dataset in DATASETS:
                make_gaps(symbol, dataset, parts[symbol,dataset], first, last, gaps)
        funding = frame_for(parts[symbol,"fundingRate"], "fundingRate", 0, SEAL_MS)
        ic_parts, hourly_parts, quarter_parts = [], [], []
        statuses = None
        funding_nan = {}
        feature_count = None
        for year in range(first.year, last_active.year + 1):
            low = epoch(dt.date(year - 1,12,1))
            high = min(SEAL_MS, epoch(dt.date(year + 1,1,2)))
            def read(sym, dataset):
                return frame_for(parts[sym,dataset], dataset, low, high)
            bars = read(symbol,"klines")
            btc = bars if symbol == "BTCUSDT" else read("BTCUSDT","klines")
            eth = bars if symbol == "ETHUSDT" else read("ETHUSDT","klines")
            hour, quarter, ic, statuses, counts = compute_atlas(
                symbol, bars, btc, eth, read(symbol,"markPriceKlines"), read(symbol,"indexPriceKlines"),
                read(symbol,"premiumIndexKlines"), read(symbol,"metrics"), funding, year, listing, int(args.delisted), args.core)
            feature_count = sum(c not in ("symbol","ts_utc","delisted") and not c.startswith("fwd_") for c in hour.columns)
            funding_nan[str(year)] = counts
            ic_parts.append(ic)
            for kind, panel, output in [("panel60",hour,hourly_parts), ("panel15",quarter,quarter_parts)]:
                if panel is None:
                    continue
                if kind == "panel15" and not args.core:
                    continue
                path = temp / f"{kind}_{symbol}_{year}.parquet"
                panel.to_parquet(path, compression="zstd", index=False)
                output.append(path)
            print(f"{symbol} year={year} features={feature_count} funding_outside_coverage={counts}", flush=True)
            del hour, quarter, ic, btc, eth, bars
        combined_ic = pd.concat(ic_parts, ignore_index=True)
        # A pre-listing or post-delisting year has zero eligible pairs.
        # Keep those cells explicit to make the cross-coin evidence countable.
        group_keys = ["symbol","feature","branch","horizon_min"]
        cells = combined_ic[group_keys].drop_duplicates().merge(
            pd.DataFrame({"year":range(2019, 2026)}), how="cross")
        combined_ic = cells.merge(combined_ic, on=group_keys+["year"], how="left", validate="one_to_one")
        combined_ic["n"] = combined_ic["n"].fillna(0).astype("int64")
        combined_ic.to_parquet(dest / f"ic_{symbol}.parquet", index=False, compression="zstd")
        combine_panels(hourly_parts, dest, f"panel60_{symbol}")
        combine_panels(quarter_parts, dest, f"panel15_{symbol}")
        sources = [rec for group in parts.values() for rec in group]
        dropped = sum(rec["dropped"] for rec in sources)
        files = [{"name": path.name, "bytes":path.stat().st_size, "sha256":file_sha(path)} for path in sorted(dest.iterdir())]
        if any(f["bytes"] >= 450000000 for f in files):
            raise ValueError("Output exceeds 450 MB")
        receipt = dict(symbol=symbol, job_id=os.getenv("GITHUB_RUN_ID","LOCAL"), account=os.getenv("GITHUB_REPOSITORY_OWNER","LOCAL"),
                       runner=os.getenv("RUNNER_NAME","LOCAL"), start_utc=started, end_utc=dt.datetime.now(dt.timezone.utc).isoformat(),
                       sources=[{k:rec[k] for k in ("key","bytes","sha256")} for rec in sources],
                       rows_dropped_by_safe_filter=dropped, feature_count=feature_count, FEATURE_STATUS=statuses,
                       outputs=files, code_commit_sha=os.getenv("GITHUB_SHA",""), funding_after_last= funding_nan,
                       listing_proxy="earliest verified trade kline open timestamp")
        (dest / f"receipt_{symbol}.json").write_text(json.dumps(receipt, ensure_ascii=False, indent=2, default=lambda x:x.item()), encoding="utf-8")
        print(f"{symbol} SAFE rows dropped={dropped} outputs={len(files)}", flush=True)


def repair_funding_gaps(args):
    start = dt.datetime.now(dt.timezone.utc).isoformat()
    symbol = args.symbol
    if not symbol or not symbol.isalnum() or not symbol.endswith("USDT"):
        raise ValueError("Invalid USD-M symbol")
    root = args.repair_base.resolve(strict=True)
    dest = args.output.resolve()
    if root == dest or dest.is_relative_to(root):
        raise ValueError("Repair output overlaps its input")
    dest.mkdir(parents=True,exist_ok=True)
    if any(dest.iterdir()):
        raise ValueError("Repair output must be empty")
    def find_input(name,required=True):
        if Path(name).name != name or name in (".",".."):
            raise ValueError("Unsafe member name")
        found = [path for path in root.rglob(name) if path.is_file()]
        if not found and not required:
            return None
        if len(found) != 1 or not found[0].resolve().is_relative_to(root):
            raise ValueError(f"Missing, duplicate or untrusted input {name}")
        return found[0]
    rname = f"receipt_{symbol}.json"
    original = find_input(rname)
    original_sha = file_sha(original)
    if args.base_receipt_sha256 and original_sha != args.base_receipt_sha256.lower():
        raise ValueError("Base receipt digest mismatch")
    receipt = json.loads(original.read_text(encoding="utf-8"))
    if receipt["symbol"] != symbol:
        raise ValueError("Base receipt symbol mismatch")
    gap_name, raw_name = f"gaps_{symbol}.csv", f"raw_{symbol}_funding.parquet"
    known = {}
    for entry in receipt["outputs"]:
        name = entry["name"]
        if name in known:
            raise ValueError("Duplicate base receipt member")
        path = find_input(name,required=name in (gap_name,raw_name))
        if path is not None:
            if path.stat().st_size != entry["bytes"] or file_sha(path) != entry["sha256"]:
                raise ValueError(f"Base receipt validation failed for {name}")
        known[name] = path
    raw = pq.read_table(known[raw_name],columns=["calc_time","funding_interval_hours"])
    ts = timestamp_ms(raw["calc_time"].to_pandas(),"fundingRate")
    gap_rows = []
    with known[gap_name].open(encoding="utf-8",newline="") as src:
        reader = csv.DictReader(src)
        fields = reader.fieldnames
        for row in reader:
            if row["symbol"] != symbol:
                raise ValueError("Unexpected symbol in base gaps")
            gap_rows.append(row)
    funding_days = [dt.date.fromisoformat(r["date"]) for r in gap_rows if r["dataset"] == "fundingRate"]
    if len(set(funding_days)) != len(funding_days) or not funding_days:
        raise ValueError("Missing or repeated funding calendar day")
    grid = funding_completeness(ts,raw["funding_interval_hours"].to_pylist(),min(funding_days),max(funding_days),
                                reject_interior=True)
    changed = 0
    with (dest/gap_name).open("w",encoding="utf-8",newline="") as stream:
        writer = csv.DictWriter(stream,fieldnames=fields)
        writer.writeheader()
        for row in gap_rows:
            if row["dataset"] == "fundingRate":
                day = dt.date.fromisoformat(row["date"])
                values = grid.get(day,[0,"","","",""])
                month = day.strftime("%Y-%m")
                updates = dict(zip(("rows","expected","missing_minutes","first_missing_utc","last_missing_utc"),map(str,values),strict=True))
                updates["source_key"] = binance_key(symbol,"fundingRate",month) if month < "2025-11" else ""
                changed += any(row[key] != value for key,value in updates.items())
                row.update(updates)
            writer.writerow(row)
    for entry in receipt["outputs"]:
        if entry["name"] == gap_name:
            entry.update(bytes=(dest/gap_name).stat().st_size,sha256=file_sha(dest/gap_name))
    receipt.update(base_run_id=receipt["job_id"],base_commit_sha=receipt["code_commit_sha"],
                   base_receipt_sha256=original_sha,corrected_outputs=[gap_name],
                   job_id=os.getenv("GITHUB_RUN_ID","LOCAL"),account=os.getenv("GITHUB_REPOSITORY_OWNER","LOCAL"),
                   code_commit_sha=os.getenv("GITHUB_SHA",""),runner=os.getenv("RUNNER_NAME","LOCAL"),
                   start_utc=start,end_utc=dt.datetime.now(dt.timezone.utc).isoformat())
    (dest/rname).write_text(json.dumps(receipt,ensure_ascii=False,indent=2),encoding="utf-8")
    print(f"{symbol} funding-completeness repair {changed}/{len(funding_days)} rows updated; base={original_sha}",flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--symbol")
    parser.add_argument("--core", action="store_true")
    parser.add_argument("--delisted", action="store_true")
    parser.add_argument("--first")
    parser.add_argument("--last")
    parser.add_argument("--output", type=Path, default=Path("out"))
    parser.add_argument("--local-root", type=Path)
    parser.add_argument("--repair-base",type=Path)
    parser.add_argument("--base-receipt-sha256")
    arguments = parser.parse_args()
    if arguments.smoke:
        smoke()
    elif arguments.repair_base:
        repair_funding_gaps(arguments)
    else:
        atlas_worker(arguments)
