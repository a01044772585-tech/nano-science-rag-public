"""Bounded HTTP upload decoding; never confuse absent length with an empty PDF."""
def read_upload(stream, headers, maximum):
    transfer = headers.get('Transfer-Encoding', '').strip().lower()
    length = headers.get('Content-Length')
    if transfer:
        if transfer != 'chunked' or length is not None:
            raise ValueError('上传传输头无效，请重新选择 PDF')
        result = bytearray()
        while True:
            line = stream.readline(128)
            if not line.endswith(b'\r\n'):
                raise ValueError('PDF 分块上传不完整')
            size = int(line.split(b';', 1)[0].strip(), 16)
            if size < 0 or len(result) + size > maximum:
                raise ValueError('PDF 超过大小限制')
            if size == 0:
                trailer_bytes = 0
                while True:
                    line = stream.readline(8193)
                    trailer_bytes += len(line)
                    if not line.endswith(b'\r\n') or trailer_bytes > 8192:
                        raise ValueError('PDF 上传尾部无效')
                    if line == b'\r\n':
                        break
                if not result:
                    raise ValueError('上传内容为空，请重新选择 PDF')
                return bytes(result)
            block = stream.read(size)
            if len(block) != size or stream.read(2) != b'\r\n':
                raise ValueError('PDF 分块上传不完整')
            result.extend(block)
    if length is None:
        raise ValueError('未收到上传长度或分块传输头，请重新选择 PDF 后上传')
    size = int(length)
    if size <= 0:
        raise ValueError('上传内容为空，请重新选择 PDF；这不是切分失败')
    if size > maximum:
        raise ValueError('PDF 超过大小限制')
    data = stream.read(size)
    if len(data) != size:
        raise ValueError('PDF 上传不完整')
    return data
