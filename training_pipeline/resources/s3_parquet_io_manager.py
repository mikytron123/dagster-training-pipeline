import json
import pathlib
from typing import override

import polars as pl
from dagster._utils.cached_method import cached_method

from dagster import (
    ConfigurableIOManager,
    InputContext,
    IOManager,
    OutputContext,
    ResourceDependency,
)

from .s3_client import S3_Client
from .s3_resource import S3Resource


class InnerIOManager(IOManager):
    def __init__(self, s3_client: S3_Client):
        """Initialize the IO manager with an S3 client.

        Args:
            s3_client: Client used to read and write asset objects.
        """
        self.s3_client: S3_Client = s3_client

    def _get_asset_path(self, context: InputContext | OutputContext) -> str:
        """Get the final component of an asset's key as its object path.

        Args:
            context: Dagster input or output context for the asset.

        Returns:
            The final component of the asset key.
        """
        return context.asset_key.path[-1]

    @override
    def load_input(
        self, context: InputContext
    ) -> (
        pl.DataFrame | dict | None
    ):  # pyright: ignore[reportMissingTypeArgument,reportUnknownParameterType]
        """Load an asset from S3 as JSON or Parquet.

        Args:
            context: Dagster input context identifying the asset.

        Returns:
            The decoded JSON object, Parquet DataFrame, or ``None`` if the
            object extension is unsupported.
        """
        s3_object = self.s3_client.find_object(self._get_asset_path(context))

        Key = s3_object["Key"]  # type: ignore

        if Key.endswith("json"):
            return self.s3_client.read_object(
                Key=Key, object_type="json"
            )  # pyright: ignore[reportUnknownVariableType,reportUnknownMemberType]
        elif Key.endswith("parquet"):
            return self.s3_client.read_dataframe(Key=Key)

    @override
    def handle_output(
        self,
        context: OutputContext,
        obj: (
            dict | pl.DataFrame | pl.Series | None
        ),  # pyright: ignore[reportMissingTypeArgument,reportUnknownParameterType]
    ):
        """Persist a supported asset object to S3.

        Dictionaries are written as JSON, and DataFrames or Series are written
        as Parquet. ``None`` is ignored.

        Args:
            context: Dagster output context identifying the asset.
            obj: Asset value to persist.
        """
        if isinstance(obj, dict):
            # save as json
            obj_name = f"{self._get_asset_path(context)}.json"
            path = str(pathlib.Path.cwd() / obj_name)
            with open(path, "w") as file:
                json.dump(obj, file)

            self.s3_client.upload_object(
                Key=obj_name, file_path=path, content_type="text/json"
            )

        elif isinstance(obj, (pl.DataFrame, pl.Series)):
            if isinstance(obj, pl.Series):
                obj = obj.to_frame()
            obj_name = f"{self._get_asset_path(context)}.parquet"
            self.s3_client.save_dataframe(obj, obj_name)

        elif obj is None:
            print("obj is None, No operation")
        else:
            raise Exception(f"object of type {type(obj)} not supported")
            print(f"object of type {type(obj)} not supported")


class S3ParquetIOManager(ConfigurableIOManager):
    s3_resource: ResourceDependency[S3Resource]

    @cached_method
    def inner_io_manager(self) -> InnerIOManager:
        """Create and cache the IO manager backed by the S3 resource.

        Returns:
            The inner IO manager for this resource.
        """
        return InnerIOManager(s3_client=self.s3_resource.get_client())

    @override
    def load_input(
        self, context: InputContext
    ) -> (
        dict | pl.DataFrame | None
    ):  # pyright: ignore[reportMissingTypeArgument,reportUnknownParameterType]
        """Load an asset through the configured inner IO manager.

        Args:
            context: Dagster input context identifying the asset.

        Returns:
            The loaded JSON object, DataFrame, or ``None``.
        """
        return self.inner_io_manager().load_input(
            context
        )  # pyright: ignore[reportUnknownVariableType,reportUnknownMemberType]

    @override
    def handle_output(
        self,
        context: OutputContext,
        obj: (
            dict | pl.DataFrame | pl.Series | None
        ),  # pyright: ignore[reportMissingTypeArgument,reportUnknownParameterType]
    ):
        """Delegate persistence of an asset to the inner IO manager.

        Args:
            context: Dagster output context identifying the asset.
            obj: Asset value to persist.
        """
        self.inner_io_manager().handle_output(
            context, obj
        )  # pyright: ignore[reportUnknownMemberType]
