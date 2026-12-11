    
        
      
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    from pathlib import Path
    from urllib.parse import urlparse, parse_qs
    import json
    import math
    import joblib
    import pandas as pd
    
    ROOT = Path(__file__).resolve().parent
    DATA = pd.read_csv(ROOT / 'apartments_analysis_10K.csv')
    MODEL = joblib.load(ROOT / 'ml_10K/selected_model.joblib')
    METRICS = pd.read_csv(ROOT / 'ml_10K/model_comparison.csv')
    SELECTED = METRICS.loc[METRICS.cv_mae.idxmin()]
    CITIES = DATA.groupby(['state', 'cityname'])[['latitude', 'longitude']].median().reset_index()
    PETS = sorted(DATA.pets_allowed.unique().tolist())
    PLOTS = {
     'price': 'eda_10K/01_price_histogram.png', 'area': 'eda_10K/03_area_price_scatter.png',
     'states': 'eda_10K/05_state_medians.png', 'correlation': 'eda_10K/04_correlation_heatmap.png',
     'comparison': 'ml_10K/01_model_comparison.png', 'prediction': 'ml_10K/02_actual_vs_predicted.png',
     'importance': 'ml_10K/04_feature_importance.png', 'regression': 'statistics_10K/regression_coefficients.png',
    }
    
    HTML = r'''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Rental Intelligence | IS6114</title>
    <style>
    *{box-sizing:border-box}body{margin:0;background:#f4f6f8;color:#162438;font:15px/1.5 system-ui,sans-serif}header{background:#152b43;color:white;padding:28px max(5vw,20px)}header small{color:#a6d7db;letter-spacing:1.5px;font-weight:700}h1{font-size:32px;margin:7px 0}header p{margin:0;color:#d1dce5}main{max-width:1250px;margin:auto;padding:26px 22px 60px}nav{display:flex;gap:10px;flex-wrap:wrap;margin-bottom:22px}button{font:inherit;cursor:pointer;border:1px solid #cbd5df;border-radius:8px;padding:10px 16px;background:white;color:#253c52}nav button.active,.primary{background:#176c71;border-color:#176c71;color:white;font-weight:650}.metrics,.charts{display:grid;grid-template-columns:repeat(4,1fr);gap:15px}.metric,.panel,.chart{background:#fff;border:1px solid #dfe5ea;border-radius:13px;padding:20px}.metric span,.muted{color:#637487;font-size:13px}.metric strong{display:block;font-size:27px;margin:4px 0;letter-spacing:-1px}.section{display:none}.section.active{display:block}.charts{grid-template-columns:repeat(2,1fr);margin-top:16px}.chart img{width:100%;height:auto;display:block}.chart h3{margin:0 0 12px;font-size:16px}h2{font-size:22px;margin:0 0 16px}.predict-grid{display:grid;grid-template-columns:1.4fr 1fr;gap:18px}.fields{display:grid;grid-template-columns:1fr 1fr;gap:14px}label{display:block;font-size:13px;font-weight:650}input,select{width:100%;padding:11px 9px;border:1px solid #cbd5df;border-radius:7px;background:white;font:inherit;color:inherit;margin-top:5px}input[type=checkbox]{width:auto;margin-right:7px}fieldset{border:1px solid #dfe5ea;border-radius:8px;margin:18px 0;padding:12px}fieldset label{display:inline-block;margin:6px 14px 6px 0}#estimate{font-size:48px;letter-spacing:-2px;color:#176c71;font-weight:750;margin:12px 0}table{width:100%;border-collapse:collapse}th,td{text-align:left;padding:10px;border-bottom:1px solid #e7ecf0;font-size:14px}th{color:#62758a}#status{color:#b24639}.scroll{overflow:auto}.note{font-size:13px;color:#637487;margin-top:14px}@media(max-width:760px){.metrics{grid-template-columns:repeat(2,1fr)}.charts,.predict-grid{grid-template-columns:1fr}h1{font-size:26px}}
    </style></head><body><header><small>IS6114 / DATA ANALYTICS PROJECT</small><h1>Apartment Rental Intelligence</h1><p>Explore the dataset, evaluate the model, and predict monthly rent.</p></header><main>
    <nav><button class="active" data-tab="overview">Overview</button><button data-tab="eda">Exploratory Analysis</button><button data-tab="stats">Statistics</button><button data-tab="ml">Machine Learning</button><button data-tab="predict">Predict Rent</button></nav>
    <section id="overview" class="section active"><div class="metrics"><div class="metric"><span>Analysis records</span><strong id="count">—</strong></div><div class="metric"><span>Median monthly rent</span><strong id="median">—</strong></div><div class="metric"><span>Test R²</span><strong id="r2">—</strong></div><div class="metric"><span>Test MAE</span><strong id="mae">—</strong></div></div><div class="charts"><div class="chart"><h3>Rental price distribution</h3><img src="/plots/price" alt="Histogram"></div><div class="chart"><h3>Geographical differences</h3><img src="/plots/states" alt="State medians"></div></div><div class="panel" style="margin-top:16px"><h2>Dataset preview</h2><div class="scroll"><table id="preview"></table></div></div><p class="note">Source: UCI Apartment for Rent Classified (2019), CC BY 4.0. Historical US listing prices, not current market valuations.</p></section>
    <section id="eda" class="section"><h2>Exploratory data analysis</h2><div class="charts"><div class="chart"><h3>Area and rent</h3><img src="/plots/area"></div><div class="chart"><h3>Correlation matrix</h3><img src="/plots/correlation"></div><div class="chart"><h3>Price distribution</h3><img src="/plots/price"></div><div class="chart"><h3>State medians</h3><img src="/plots/states"></div></div></section>
    <section id="stats" class="section"><h2>Statistical analysis</h2><div class="panel"><h3>Hypothesis test results</h3><div class="scroll"><table id="tests"></table></div></div><div class="charts"><div class="chart"><h3>Regression coefficients</h3><img src="/plots/regression"></div><div class="panel"><h3>Interpretation</h3><p>Apartment size and location are associated with rent. An association is not evidence of causation. The regression uses log prices and controls for other measured features.</p></div></div></section>
    <section id="ml" class="section"><h2>Machine learning performance</h2><div class="panel"><div class="scroll"><table id="models"></table></div></div><div class="charts"><div class="chart"><h3>Actual vs. predicted</h3><img src="/plots/prediction"></div><div class="chart"><h3>Feature importance</h3><img src="/plots/importance"></div></div></section>
    <section id="predict" class="section"><div class="predict-grid"><form id="predict-form" class="panel"><h2>Apartment specifications</h2><div class="fields"><label>State<select id="state" required></select></label><label>City<select id="city" required></select></label><label>Area (sq ft)<input id="square_feet" type="number" min="107" max="11318" value="900" required></label><label>Bedrooms<input id="bedrooms" type="number" min="0" max="9" value="2" required></label><label>Bathrooms<input id="bathrooms" type="number" min="1" max="8.5" step="0.5" value="2" required></label><label>Pet policy<select id="pets_allowed"></select></label></div><fieldset><legend>Amenities</legend><label><input type="checkbox" id="amenities_known" checked>Amenity information known</label><br><label><input type="checkbox" id="pool_listed">Pool</label><label><input type="checkbox" id="gym_listed">Gym</label><label><input type="checkbox" id="parking_listed">Parking</label><label><input type="checkbox" id="washer_dryer_listed">Washer/dryer</label></fieldset><button class="primary" type="submit">Predict monthly rent</button><p id="status" role="alert"></p></form><div class="panel"><span class="muted">ESTIMATED MONTHLY RENT</span><div id="estimate" aria-live="polite">—</div><p id="details" class="muted">Enter property details and click Predict.</p><hr style="border:0;border-top:1px solid #dfe5ea;margin:24px 0"><strong>Random Forest Regressor</strong><p class="muted">The model is loaded from the saved joblib file. Prediction uses median coordinates for the selected city. Unchecked amenities mean not mentioned. Results are for academic demonstration only.</p></div></div></section></main>
    <script>
    const $=id=>document.getElementById(id), usd=n=>new Intl.NumberFormat('en-US',{style:'currency',currency:'USD',maximumFractionDigits:2}).format(n);
    async function api(path, opts){const res=await fetch(path,opts), data=await res.json();if(!res.ok)throw Error(data.error||'Request failed');return data}
    function options(id,items,preferred){$(id).replaceChildren(...items.map(v=>new Option(v,v)));if(items.includes(preferred))$(id).value=preferred}
    function table(id,rows){const t=$(id);t.replaceChildren();if(!rows.length)return;const keys=Object.keys(rows[0]);const header=t.createTHead().insertRow();for(const k of keys){const th=document.createElement('th');th.textContent=k;header.append(th)}const body=t.createTBody();for(const row of rows){const tr=body.insertRow();for(const k of keys){const td=tr.insertCell();td.textContent=row[k]??'—'}}}
    for(const btn of document.querySelectorAll('nav button'))btn.onclick=()=>{document.querySelectorAll('nav button,.section').forEach(e=>e.classList.remove('active'));btn.classList.add('active');$(btn.dataset.tab).classList.add('active')};
    async function cities(preferred){const result=await api('/api/cities?state='+encodeURIComponent($('state').value));options('city',result.cities,preferred)}
    $('state').onchange=()=>cities().catch(e=>$('status').textContent=e.message);
    const flags=['pool_listed','gym_listed','parking_listed','washer_dryer_listed'];$('amenities_known').onchange=()=>flags.forEach(k=>{$(k).disabled=!$('amenities_known').checked;if($(k).disabled)$(k).checked=false});
    $('predict-form').onsubmit=async e=>{e.preventDefault();$('status').textContent='';$('estimate').textContent='…';try{let body={state:$('state').value,cityname:$('city').value,pets_allowed:$('pets_allowed').value};for(const k of ['square_feet','bedrooms','bathrooms'])body[k]=Number($(k).value);for(const k of ['amenities_known',...flags])body[k]=Number($(k).checked);const d=await api('/api/predict',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)});$('estimate').textContent=usd(d.predicted_price);$('details').textContent=body.cityname+', '+body.state+' · '+body.square_feet+' sq ft · Monthly listing estimate'}catch(e){$('estimate').textContent='—';$('status').textContent=e.message}};
    (async()=>{try{const d=await api('/api/overview');$('count').textContent=d.records.toLocaleString();$('median').textContent=usd(d.median);$('r2').textContent=d.r2.toFixed(4);$('mae').textContent=usd(d.mae);table('preview',d.preview);table('models',d.models);table('tests',d.tests);options('state',d.states,'WI');options('pets_allowed',d.pets,'Unknown');await cities('Milwaukee')}catch(e){$('status').textContent=e.message;console.error(e)}})();
    </script></body></html>'''
    
    def predict(payload):
        state, city = payload['state'], payload['cityname']
        loc = CITIES[(CITIES.state == state) & (CITIES.cityname == city)]
        if loc.empty or payload['pets_allowed'] not in PETS:
            raise ValueError('Choose a valid city, state and pet policy.')
        row = {k: float(payload[k]) for k in ('square_feet','bedrooms','bathrooms')}
        if not all(math.isfinite(v) for v in row.values()) or not (107 <= row['square_feet'] <= 11318 and 0 <= row['bedrooms'] <= 9 and row['bedrooms'].is_integer() and 1 <= row['bathrooms'] <= 8.5):
            raise ValueError('Property values must be within dataset ranges.')
        row.update(state=state, cityname=city, pets_allowed=payload['pets_allowed'], latitude=float(loc.iloc[0].latitude), longitude=float(loc.iloc[0].longitude))
        for key in ('amenities_known','pool_listed','gym_listed','parking_listed','washer_dryer_listed'):
            if payload[key] not in (0,1): raise ValueError('Amenity flags must be 0 or 1.')
            row[key] = int(payload[key])
        if not row['amenities_known']:
            for key in ('pool_listed','gym_listed','parking_listed','washer_dryer_listed'): row[key]=0
        return {'predicted_price': float(MODEL.predict(pd.DataFrame([row], columns=MODEL.feature_names_in_))[0])}
    
    class Handler(BaseHTTPRequestHandler):
        def send(self, body, kind, code=200):
            self.send_response(code); self.send_header('Content-Type',kind); self.send_header('Content-Length',str(len(body))); self.end_headers(); self.wfile.write(body)
        def json(self, data, code=200): self.send(json.dumps(data, allow_nan=False).encode(), 'application/json; charset=utf-8', code)
        def do_GET(self):
            u=urlparse(self.path)
            if u.path=='/': self.send(HTML.encode(),'text/html; charset=utf-8')
            elif u.path=='/api/overview':
                models=METRICS[['model','cv_mae','test_mae','test_rmse','test_r2']].round(4).to_dict('records')
                tests=pd.read_csv(ROOT/'statistics_10K/hypothesis_tests.csv').fillna('').to_dict('records')
                self.json({'records':len(DATA),'median':float(DATA.price.median()),'r2':float(SELECTED.test_r2),'mae':float(SELECTED.test_mae),'states':sorted(CITIES.state.unique().tolist()),'pets':PETS,'preview':DATA[['cityname','state','square_feet','bedrooms','bathrooms','price']].head(8).to_dict('records'),'models':models,'tests':tests})
            elif u.path=='/api/cities':
                state=parse_qs(u.query).get('state',[''])[0];self.json({'cities':sorted(CITIES.loc[CITIES.state==state,'cityname'].tolist())})
            elif u.path.startswith('/plots/') and u.path[7:] in PLOTS:
                self.send((ROOT/PLOTS[u.path[7:]]).read_bytes(),'image/png')
            else: self.json({'error':'Not found'},404)
        def do_POST(self):
            if self.path!='/api/predict': self.json({'error':'Not found'},404);return
            try:
                n=int(self.headers.get('Content-Length','0'))
                if not 0<n<=16384: raise ValueError('Invalid request size.')
                self.json(predict(json.loads(self.rfile.read(n))))
            except (ValueError, KeyError, TypeError) as e: self.json({'error':str(e)},400)
    
    if __name__=='__main__':
        print('Rental Intelligence is running at http://127.0.0.1:8000',flush=True)
        try: ThreadingHTTPServer(('127.0.0.1',8000),Handler).serve_forever()
        except KeyboardInterrupt: print('\nServer stopped.')
    
