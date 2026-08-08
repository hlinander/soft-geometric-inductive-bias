import logging

LOG = logging.getLogger(__name__)
FORMAT = '[%(filename)s:%(lineno)s - %(funcName)20s() ] %(message)s'
logging.basicConfig(format=FORMAT)
LOG.setLevel(logging.DEBUG)
