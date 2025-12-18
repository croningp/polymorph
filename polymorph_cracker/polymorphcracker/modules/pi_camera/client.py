"""
.. module:: pi_camera.client
    :platforms: Unix
    :synopsis: Module for connecting to the ArduCamPIServer and requesting
        either a video or image is taken

.. moduleauthor:: Cronin Lab 2021
"""

import socket
from ...constants import POLYMORPH_IP
from jsonrpc.jsonrpc2 import JSONRPC20Request

class ArduCamPiClient:
    """Main client class to be called from the PolyManger

    Args:
        server_addr (str): Address of the server
        server_port (int, optional): Port to connect to
    """

    def __init__(self, server_addr: str, server_port: int = 9000):
        self.address = (server_addr, server_port)

    def connect_and_send(self, msg: bytes):
        """Connects to the server and sends the request

        Args:
            msg (bytes): Message to send
        """

        # Create the socket and connect
        connection = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        connection.connect(self.address)

        # Send the request
        connection.sendall(msg)

        # Close connection
        connection.shutdown(socket.SHUT_RDWR)
        connection.close()

    def image(self, camera_id: str, img_name: str, savepath: str):
        """Invokes RPC method
        Requests the server takes an image from the given camera and
        sends it back tothe client via SCP

        Args:
            camera_id (str): ID of the camera to access
            img_name (str): Name of the image
            savepath (str): Save location on the client FS
        """

        # Create and encode request
        request = JSONRPC20Request(
            method="image", params=[camera_id, img_name, POLYMORPH_IP, savepath]
        ).json.encode("utf-8")

        # Send to server
        self.connect_and_send(request)

    def video(
        self, camera_id: str, video_time: int, video_name: str, savepath: str
    ):
        """Invokes RPC method
        Requests the server records a video from the given camera and sends
        it back to the client via SCP

        Args:
            camera_id (str): Camera ID to access
            video_time (int): Time to record the video for
            video_name (str): Name of the video
            savepath (str): Save location on the clinet FS
        """

        # Create and encode request
        request = JSONRPC20Request(
            method="video",
            params=[
                camera_id,
                video_time * 1000,
                video_name,
                POLYMORPH_IP,
                savepath
            ]
        ).json.encode("utf-8")

        # Send to server
        self.connect_and_send(request)

    def live_feed(self, camera_id: str, feed_time: str):
        """Invokes RPC method
        Requests the camera opens a live feed for X seconds

        Args:
            camera_id (str): Camera ID to access
            feed_time (str): Time for live feed to stay open (secs)
        """

        # Create and encode request
        request = JSONRPC20Request(
            method="live_feed",
            params=[camera_id, feed_time * 1000]
        ).json.encode("utf-8")

        # Send to server
        self.connect_and_send(request)
