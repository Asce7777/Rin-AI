"""Bound Qt→WebEngine pose delivery to one in-flight frame, even if GPU stalls."""
class FrameGate:
    def __init__(self):
        self.pending=False
        self.generation=0

    def reset(self):
        self.generation+=1
        self.pending=False

    def send(self,frame,dispatch):
        if self.pending:return False
        self.generation+=1
        current=self.generation
        self.pending=True
        def done(*_):
            if current==self.generation:self.pending=False
        try:dispatch(frame,done)
        except Exception:
            done();raise
        return True
