#!/usr/bin/env python3
import panel as pn
from stocks.utils import make_plots

interval_ = pn.widgets.Select(name='1h', options=['1h','1d','5m','1m'])
stock_ = pn.widgets.Select(name='U', options=['NBIS','CRVW', 'TE', 'U', 'CRML', 'UUUU'])


@pn.depends(stock_.param.value, interval_.param.value)
def stock_plot(ticker: str, interval: str):
    return make_plots(ticker, interval)

dashboard = pn.template.FastListTemplate(
    title="Stock Dashboard",
    header = pn.Row(stock_, interval_),
    main=pn.Column(
        pn.panel(stock_plot),
    ),  
).servable()