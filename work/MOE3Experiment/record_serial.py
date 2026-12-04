"""Record serial output without uploading. Run after manually uploading a generated sketch."""
import argparse,csv,json,time
from pathlib import Path
from datetime import datetime
import serial

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--port',required=True)
    ap.add_argument('--dimension',type=int,required=True)
    ap.add_argument('--storage',choices=['ram','const'],required=True)
    ap.add_argument('--output',type=Path,required=True)
    args=ap.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    (args.output/'metadata.json').write_text(json.dumps(vars(args),default=str,indent=2))
    print('Close Arduino Serial Monitor first. Enter image size (e.g. 8.8). Ctrl+C ends recording.')
    import threading
    with serial.Serial(args.port,9600,timeout=0.5) as port, (args.output/'serial.log').open('w',buffering=1) as log, (args.output/'memory.csv').open('w',newline='') as f:
        writer=csv.writer(f);writer.writerow(['timestamp','dimension','storage','stage','model_bytes','image_bytes','layer_arrays_bytes','min_observed_stack_heap_gap']);f.flush()
        def send_input():
            while True:
                try: line=input()
                except EOFError:return
                if not port.is_open:return
                port.write((line+'\n').encode())
        threading.Thread(target=send_input,daemon=True).start()
        try:
            while True:
                line=port.readline().decode('utf-8',errors='replace').strip()
                if not line:continue
                timestamp=datetime.now().isoformat();print(line);log.write(timestamp+' '+line+'\n')
                if line.startswith('MOE3,'):
                    values=line.split(',')
                    if len(values)==10:
                        metrics=dict(zip(values[2::2],values[3::2]))
                        writer.writerow([timestamp,args.dimension,args.storage,values[1]]+[metrics.get(k,'') for k in ['model_bytes','image_bytes','layer_arrays_bytes','min_observed_stack_heap_gap']]);f.flush()
        except KeyboardInterrupt:print('\nRecording finished.')

if __name__=='__main__':main()
