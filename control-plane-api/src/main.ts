import 'reflect-metadata';
import { Logger, ValidationPipe, VersioningType } from '@nestjs/common';
import { NestFactory } from '@nestjs/core';
import { MicroserviceOptions, Transport } from '@nestjs/microservices';
import { DocumentBuilder, SwaggerModule } from '@nestjs/swagger';
import { AppModule } from '@/app.module';

async function bootstrap(): Promise<void> {
  const logger = new Logger('ArgusControlPlane');
  const app = await NestFactory.create(AppModule);

  app.enableCors({
    origin: '*',
    methods: ['GET', 'POST', 'PATCH', 'PUT', 'DELETE'],
  });

  app.enableVersioning({ type: VersioningType.URI, defaultVersion: '1' });
  app.setGlobalPrefix('api', { exclude: ['/health'] });

  app.useGlobalPipes(
    new ValidationPipe({
      whitelist: true,
      transform: true,
    }),
  );

  const swaggerConfig = new DocumentBuilder()
    .setTitle('ARGUS-Vision Control Plane API')
    .setDescription('NestJS microservice for Kafka CV detection ingestion, SSE streaming, and operator alert triage.')
    .setVersion('0.1.0')
    .build();
  const document = SwaggerModule.createDocument(app, swaggerConfig);
  SwaggerModule.setup('api/docs', app, document);

  if (process.env.KAFKA_ENABLED === 'true') {
    const brokers = (process.env.KAFKA_BOOTSTRAP_SERVERS ?? 'localhost:9092').split(',');
    app.connectMicroservice<MicroserviceOptions>({
      transport: Transport.KAFKA,
      options: {
        client: {
          clientId: 'argus-control-plane',
          brokers,
        },
        consumer: {
          groupId: 'argus-control-plane-group',
          allowAutoTopicCreation: true,
        },
      },
    });
    await app.startAllMicroservices();
    logger.log(`Kafka consumer attached to brokers: ${brokers.join(', ')}`);
  }

  const port = Number(process.env.CONTROL_PLANE_PORT ?? 4100);
  await app.listen(port);
  logger.log(`Control plane HTTP + SSE listening on port ${port}`);
}

void bootstrap();
