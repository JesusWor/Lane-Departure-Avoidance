import os
import sys
import numpy as np
from mcap.reader import make_reader
from mcap_ros2.decoder import DecoderFactory

path = sys.argv[1]
out_dir = os.path.join(os.path.dirname(os.path.abspath(path)), "attachments")
os.makedirs(out_dir, exist_ok=True)

with open(path, "rb") as f:
    rd = make_reader(f, decoder_factories=[DecoderFactory()])
    summ = rd.get_summary()
    counts = summ.statistics.channel_message_counts
    print("== TOPICS ==")
    for cid, ch in sorted(summ.channels.items(), key=lambda kv: kv[1].topic):
        sch = summ.schemas.get(ch.schema_id)
        print(f"{ch.topic:60s} {sch.name if sch else '-':55s} {counts.get(cid, 0)}")

    print("\n== ESTADISTICAS ==")
    vals = {"/spdg/vehicle_speed": [], "/spdg/yaw_rate": []}
    for _, ch, msg, dec in rd.iter_decoded_messages(topics=list(vals)):
        vals[ch.topic].append(float(dec.data))
    for k, v in vals.items():
        a = np.array(v)
        if len(a):
            print(f"{k}: n={len(a)} min={a.min():.3f} mediana={np.median(a):.3f} "
                  f"p95={np.percentile(a, 95):.3f} max={a.max():.3f}")

with open(path, "rb") as f:
    print("\n== ADJUNTOS ==")
    for att in make_reader(f).iter_attachments():
        name = os.path.basename(att.name) or "adjunto"
        with open(os.path.join(out_dir, name), "wb") as g:
            g.write(att.data)
        print(f"{att.name}  ({att.media_type}, {len(att.data)} bytes)")
print("\nadjuntos guardados en:", out_dir)