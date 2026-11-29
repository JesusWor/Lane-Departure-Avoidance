import re
import sys
from mcap.reader import make_reader
from mcap.writer import Writer

src, dst = sys.argv[1], sys.argv[2]
KEEP = re.compile(
    r"^(/zed_x_front/(left|right)/image_color/compressed"
    r"|/spdg/.*|/sbg/ekf_nav|/tracking/fastpoly_smart/.*|/detection/objects"
    r"|/radar_.*/ObjectList|/lio/.*|/localization/.*|/planner/.*|/tf_static)$"
)

with open(src, "rb") as fi, open(dst, "wb") as fo:
    rd = make_reader(fi)
    w = Writer(fo)
    w.start()
    schemas, channels = {}, {}
    n = 0
    for schema, ch, msg in rd.iter_messages():
        if not KEEP.match(ch.topic):
            continue
        if ch.id not in channels:
            if schema and schema.id not in schemas:
                schemas[schema.id] = w.register_schema(
                    name=schema.name, encoding=schema.encoding, data=schema.data)
            channels[ch.id] = w.register_channel(
                topic=ch.topic, message_encoding=ch.message_encoding,
                schema_id=schemas[schema.id] if schema else 0,
                metadata=ch.metadata)
        w.add_message(channels[ch.id], msg.log_time, msg.data, msg.publish_time)
        n += 1
        if n % 100000 == 0:
            print(n, "mensajes copiados", flush=True)
    fi.seek(0)
    for att in make_reader(fi).iter_attachments():
        w.add_attachment(att.create_time, att.log_time, att.name, att.media_type, att.data)
    w.finish()
print("listo:", n, "mensajes ->", dst)